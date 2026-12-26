# Copyright 2026 Overbank Labs LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Zero-MPI Hydrological Sub-Basin DAG Partitioner for Distributed Clusters.

Partitions a large multi-reach river network into independent upstream/downstream sub-basin
``drip.Model`` units connected strictly by 1D reach boundary hydrograph handoffs ``Q(t)``.
Executes each topological wave of sub-basins concurrently across:
  - ``backend="threads"`` (local ``ThreadPoolExecutor``, GIL-released Rust)
  - ``backend="processes"`` (local ``multiprocessing`` ``spawn`` pool via validated ``pickle``)
  - ``backend="dask"`` (any ``dask.distributed.Client`` across a multi-node cluster)
  - ``backend="ray"`` (any active Ray cluster)
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
import multiprocessing as mp
import pickle
from typing import Any
import numpy as np

import drip
from .results import SimulationResult


@dataclass
class SubBasinPartition:
    """A self-contained sub-basin model slice within a distributed river network."""

    partition_id: Any
    model: drip.Model
    local_to_global_reach: list[int]
    global_to_local_reach: dict[int, int]
    hru_global_indices: list[int]
    # List of (src_local_reach, dst_partition_id, dst_local_reach)
    outgoing_links: list[tuple[int, Any, int]] = field(default_factory=list)


def _execute_partition_task(
    payload: bytes,
    precip_slice: np.ndarray,
    temp_slice: np.ndarray,
    extra_forcings: dict[str, Any],
    reach_inflows: dict[int, np.ndarray] | None,
    reach_diversions: dict[int, np.ndarray] | None,
    reservoir_releases: dict[int, np.ndarray] | None,
    threads_per_worker: int,
) -> dict[str, Any]:
    """Top-level picklable worker function for process / Dask / Ray cluster nodes."""
    model: drip.Model = pickle.loads(payload)
    model.reset()
    res = model.run(
        precip_slice,
        temp_slice,
        solar_rad=extra_forcings.get("solar_rad"),
        vapor_press=extra_forcings.get("vapor_press"),
        wind_speed=extra_forcings.get("wind_speed"),
        pet=extra_forcings.get("pet"),
        months=extra_forcings.get("months"),
        temp_min=extra_forcings.get("temp_min"),
        temp_max=extra_forcings.get("temp_max"),
        timestamps=extra_forcings.get("timestamps"),
        reach_inflows=reach_inflows,
        reach_diversions=reach_diversions,
        reservoir_releases=reservoir_releases,
        num_threads=threads_per_worker,
    )
    return {
        "reach_streamflow_m3_s": res.reach_streamflow_m3_s,
        "mean_swe_mm": res.mean_swe_mm,
        "mean_soil_moisture": res.mean_soil_moisture,
        "cumulative_balance_error_m3": float(res.cumulative_balance_error_m3),
        "external_inflow_m3": float(res.external_inflow_m3),
        "diversion_outflow_m3": float(res.diversion_outflow_m3),
        "deep_leakage_m3": float(res.deep_leakage_m3),
    }


def _slice_forcing_for_hrus(arr: Any, hru_indices: list[int]) -> Any:
    if arr is None:
        return None
    a = np.asarray(arr)
    if a.ndim == 1:
        return a
    if a.ndim == 2:
        if a.shape[1] == 1:
            return a
        return np.ascontiguousarray(a[:, hru_indices])
    return a


class DistributedBasinNetwork:
    """Topologically ordered collection of sub-basin ``Model`` partitions for cluster execution."""

    def __init__(
        self,
        partitions: dict[Any, SubBasinPartition],
        wave_levels: list[list[Any]],
        global_downstream: list[int | None],
        n_global_reaches: int,
        n_global_hrus: int,
    ) -> None:
        self.partitions = partitions
        self.wave_levels = wave_levels
        self.global_downstream = global_downstream
        self.n_global_reaches = n_global_reaches
        self.n_global_hrus = n_global_hrus

    def run(
        self,
        precip_mm: np.ndarray,
        temp_c: np.ndarray,
        solar_rad: np.ndarray | None = None,
        vapor_press: np.ndarray | None = None,
        wind_speed: np.ndarray | None = None,
        pet: np.ndarray | None = None,
        months: np.ndarray | None = None,
        temp_min: np.ndarray | None = None,
        temp_max: np.ndarray | None = None,
        timestamps: Any = None,
        reach_inflows: dict[int, np.ndarray] | None = None,
        reach_diversions: dict[int, np.ndarray] | None = None,
        reservoir_releases: dict[int, np.ndarray] | None = None,
        backend: str = "threads",
        client: Any = None,
        max_workers: int | None = None,
        threads_per_worker: int = 1,
    ) -> SimulationResult:
        """Execute all sub-basin partitions in topological wave order across the chosen cluster backend.

        Supported ``backend`` values:
          - ``"threads"``: local ``ThreadPoolExecutor`` (GIL-released Rust)
          - ``"processes"``: local ``ProcessPoolExecutor`` with ``spawn`` context (via ``pickle``)
          - ``"dask"``: distributed execution via ``dask.distributed.Client`` (pass ``client=``)
          - ``"ray"``: distributed execution via active Ray cluster
        """
        p_arr = np.asarray(precip_mm, dtype=np.float64)
        t_arr = np.asarray(temp_c, dtype=np.float64)
        n_steps = int(p_arr.shape[0])

        # Accumulate boundary inflows destined for each (partition_id -> {local_reach_idx: 1D array})
        pending_inflows: dict[Any, dict[int, np.ndarray]] = {pid: {} for pid in self.partitions}
        if reach_inflows:
            for g_r, series in reach_inflows.items():
                s_arr = np.asarray(series, dtype=np.float64)
                for pid, part in self.partitions.items():
                    if int(g_r) in part.global_to_local_reach:
                        lr = part.global_to_local_reach[int(g_r)]
                        pending_inflows[pid][lr] = pending_inflows[pid].get(lr, np.zeros(n_steps)) + s_arr

        part_divs: dict[Any, dict[int, np.ndarray]] = {pid: {} for pid in self.partitions}
        if reach_diversions:
            for g_r, series in reach_diversions.items():
                s_arr = np.asarray(series, dtype=np.float64)
                for pid, part in self.partitions.items():
                    if int(g_r) in part.global_to_local_reach:
                        part_divs[pid][part.global_to_local_reach[int(g_r)]] = s_arr

        part_rels: dict[Any, dict[int, np.ndarray]] = {pid: {} for pid in self.partitions}
        if reservoir_releases:
            for g_r, series in reservoir_releases.items():
                s_arr = np.asarray(series, dtype=np.float64)
                for pid, part in self.partitions.items():
                    if int(g_r) in part.global_to_local_reach:
                        part_rels[pid][part.global_to_local_reach[int(g_r)]] = s_arr

        global_reach_q = np.zeros((n_steps, self.n_global_reaches), dtype=np.float64)
        weighted_swe = np.zeros(n_steps, dtype=np.float64)
        weighted_sm = np.zeros(n_steps, dtype=np.float64)
        total_bal_err = 0.0
        total_div_out = 0.0
        total_deep_leak = 0.0

        def _build_args(pid: Any) -> tuple[Any, ...]:
            part = self.partitions[pid]
            extra = {
                "solar_rad": _slice_forcing_for_hrus(solar_rad, part.hru_global_indices),
                "vapor_press": _slice_forcing_for_hrus(vapor_press, part.hru_global_indices),
                "wind_speed": _slice_forcing_for_hrus(wind_speed, part.hru_global_indices),
                "pet": _slice_forcing_for_hrus(pet, part.hru_global_indices),
                "months": _slice_forcing_for_hrus(months, part.hru_global_indices),
                "temp_min": _slice_forcing_for_hrus(temp_min, part.hru_global_indices),
                "temp_max": _slice_forcing_for_hrus(temp_max, part.hru_global_indices),
                "timestamps": timestamps,
            }
            return (
                pickle.dumps(part.model),
                _slice_forcing_for_hrus(p_arr, part.hru_global_indices),
                _slice_forcing_for_hrus(t_arr, part.hru_global_indices),
                extra,
                pending_inflows[pid] or None,
                part_divs[pid] or None,
                part_rels[pid] or None,
                int(max(1, threads_per_worker)),
            )

        def _run_wave(wave: list[Any]) -> dict[Any, dict[str, Any]]:
            if backend == "threads":
                workers = max_workers or max(1, len(wave))
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futs = {pid: pool.submit(_execute_partition_task, *_build_args(pid)) for pid in wave}
                    return {pid: f.result() for pid, f in futs.items()}
            elif backend == "processes":
                workers = max_workers or max(1, len(wave))
                ctx = mp.get_context("spawn")
                with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
                    futs = {pid: pool.submit(_execute_partition_task, *_build_args(pid)) for pid in wave}
                    return {pid: f.result() for pid, f in futs.items()}
            elif backend == "dask":
                if client is None:
                    raise ValueError("backend='dask' requires a dask.distributed.Client via client=...")
                futs = {pid: client.submit(_execute_partition_task, *_build_args(pid)) for pid in wave}
                return {pid: f.result() for pid, f in futs.items()}
            elif backend == "ray":
                try:
                    import ray
                except ImportError as exc:
                    raise ImportError("backend='ray' requires ray to be installed") from exc
                remote_fn = ray.remote(_execute_partition_task)
                refs = {pid: remote_fn.remote(*_build_args(pid)) for pid in wave}
                return {pid: ray.get(ref) for pid, ref in refs.items()}
            else:
                raise ValueError(
                    f"Unsupported cluster backend '{backend}'. Choose 'threads', 'processes', 'dask', or 'ray'."
                )

        # Execute topological waves and hand off 1D cross-partition outlet hydrographs downstream
        for wave in self.wave_levels:
            wave_out = _run_wave(wave)
            for pid in wave:
                part = self.partitions[pid]
                out = wave_out[pid]
                local_q = out["reach_streamflow_m3_s"]
                for local_r, global_r in enumerate(part.local_to_global_reach):
                    global_reach_q[:, global_r] = local_q[:, local_r]

                hru_weight = len(part.hru_global_indices) / max(1, self.n_global_hrus)
                weighted_swe += out["mean_swe_mm"] * hru_weight
                weighted_sm += out["mean_soil_moisture"] * hru_weight
                total_bal_err += out["cumulative_balance_error_m3"]
                total_div_out += out["diversion_outflow_m3"]
                total_deep_leak += out["deep_leakage_m3"]

                for src_lr, dst_pid, dst_lr in part.outgoing_links:
                    q_handoff = local_q[:, src_lr]
                    prev = pending_inflows[dst_pid].get(dst_lr)
                    pending_inflows[dst_pid][dst_lr] = q_handoff.copy() if prev is None else prev + q_handoff

        # Compute global topological outlet sum (reaches with global_downstream[r] is None)
        outlet_indices = [r for r, ds in enumerate(self.global_downstream) if ds is None]
        if outlet_indices:
            outlet_q = np.sum(global_reach_q[:, outlet_indices], axis=1)
        else:
            outlet_q = global_reach_q[:, -1].copy()

        return SimulationResult({
            "streamflow_m3_s": outlet_q,
            "reach_streamflow_m3_s": global_reach_q,
            "mean_swe_mm": weighted_swe,
            "mean_soil_moisture": weighted_sm,
            "cumulative_balance_error_m3": total_bal_err,
            "diversion_outflow_m3": total_div_out,
            "deep_leakage_m3": total_deep_leak,
        })


def partition_distributed_basin(
    config: drip.ModelConfig | None,
    subbasins: list[dict[str, Any]],
    reaches: list[dict[str, Any]],
    partition_by: str | dict[int, Any],
    preset: str | None = None,
    params: dict[str, float] | None = None,
    custom_profiles: dict[str, dict] | None = None,
) -> DistributedBasinNetwork:
    """Partition a multi-reach distributed river network into independent sub-basin ``Model`` units.

    Each reach belongs to a partition determined by ``partition_by`` (either a key name on each
    reach dict such as ``"huc6"`` / ``"partition"`` or an explicit ``{reach_idx: partition_id}``
    mapping). Verifies the inter-partition graph is acyclic and builds Kahn's topological wave levels.
    """
    n_global_reaches = len(reaches)
    if n_global_reaches == 0:
        raise ValueError("reaches must not be empty")

    # Map original reach IDs -> dense global indices 0..n_global_reaches-1
    orig_id_to_global: dict[int, int] = {}
    for g_idx, r in enumerate(reaches):
        orig_id = int(r.get("reach_idx", g_idx))
        orig_id_to_global[orig_id] = g_idx

    global_downstream: list[int | None] = []
    reach_partition: list[Any] = []
    for g_idx, r in enumerate(reaches):
        raw_ds = r.get("downstream")
        ds_global = orig_id_to_global[int(raw_ds)] if raw_ds is not None else None
        global_downstream.append(ds_global)

        if isinstance(partition_by, dict):
            orig_id = int(r.get("reach_idx", g_idx))
            pid = partition_by.get(orig_id, partition_by.get(g_idx))
            if pid is None:
                raise KeyError(f"Reach {orig_id} missing from partition_by mapping")
        else:
            if partition_by not in r:
                raise KeyError(f"Reach {g_idx} missing partition key '{partition_by}'")
            pid = r[partition_by]
        reach_partition.append(pid)

    # Group reaches and subbasins by partition_id
    part_reaches: dict[Any, list[int]] = {}
    for g_idx, pid in enumerate(reach_partition):
        part_reaches.setdefault(pid, []).append(g_idx)

    part_subbasins: dict[Any, list[tuple[int, dict[str, Any]]]] = {pid: [] for pid in part_reaches}
    for sb_idx, sb in enumerate(subbasins):
        raw_r = int(sb.get("reach_idx", sb_idx))
        g_r = orig_id_to_global[raw_r]
        pid = reach_partition[g_r]
        part_subbasins[pid].append((sb_idx, sb))

    # Build inter-partition DAG and detect cycles via Kahn's algorithm
    part_ids = list(part_reaches.keys())
    in_degree: dict[Any, int] = {pid: 0 for pid in part_ids}
    adj: dict[Any, set[Any]] = {pid: set() for pid in part_ids}
    cross_edges: dict[Any, list[tuple[int, Any, int]]] = {pid: [] for pid in part_ids}

    global_to_local_by_part: dict[Any, dict[int, int]] = {
        pid: {g_r: l_r for l_r, g_r in enumerate(g_list)}
        for pid, g_list in part_reaches.items()
    }

    for g_u, g_v in enumerate(global_downstream):
        if g_v is None:
            continue
        pu = reach_partition[g_u]
        pv = reach_partition[g_v]
        if pu != pv:
            lu = global_to_local_by_part[pu][g_u]
            lv = global_to_local_by_part[pv][g_v]
            cross_edges[pu].append((lu, pv, lv))
            if pv not in adj[pu]:
                adj[pu].add(pv)
                in_degree[pv] += 1

    queue: deque[tuple[Any, int]] = deque((pid, 0) for pid in part_ids if in_degree[pid] == 0)
    level_map: dict[Any, int] = {}
    visited = 0
    while queue:
        u, lvl = queue.popleft()
        level_map[u] = lvl
        visited += 1
        for v in adj[u]:
            in_degree[v] -= 1
            if in_degree[v] == 0:
                parent_max = max(level_map[p] for p in part_ids if v in adj[p])
                queue.append((v, parent_max + 1))

    if visited != len(part_ids):
        raise ValueError(
            "Cycle detected in inter-partition river network DAG! "
            "Each sub-basin partition must be hydrologically upstream or downstream of others."
        )

    max_lvl = max(level_map.values(), default=0)
    wave_levels: list[list[Any]] = [[] for _ in range(max_lvl + 1)]
    for pid in part_ids:
        wave_levels[level_map[pid]].append(pid)

    # Instantiate self-contained local Model per partition
    partitions: dict[Any, SubBasinPartition] = {}
    for pid, g_reach_list in part_reaches.items():
        g2l = global_to_local_by_part[pid]
        local_reaches: list[dict[str, Any]] = []
        for l_idx, g_idx in enumerate(g_reach_list):
            r_copy = dict(reaches[g_idx])
            r_copy["reach_idx"] = l_idx
            g_ds = global_downstream[g_idx]
            if g_ds is not None and g_ds in g2l:
                r_copy["downstream"] = g2l[g_ds]
            else:
                r_copy["downstream"] = None
            local_reaches.append(r_copy)

        local_sbs: list[dict[str, Any]] = []
        hru_global_indices: list[int] = []
        for sb_idx, sb in part_subbasins[pid]:
            sb_copy = dict(sb)
            g_r = orig_id_to_global[int(sb.get("reach_idx", sb_idx))]
            sb_copy["reach_idx"] = g2l[g_r]
            local_sbs.append(sb_copy)
            hru_global_indices.append(sb_idx)

        local_model = drip.create_distributed_model(
            config=config,
            subbasins=local_sbs,
            reaches=local_reaches,
            params=params,
            preset=preset,
            custom_profiles=custom_profiles,
        )
        partitions[pid] = SubBasinPartition(
            partition_id=pid,
            model=local_model,
            local_to_global_reach=list(g_reach_list),
            global_to_local_reach=g2l,
            hru_global_indices=hru_global_indices,
            outgoing_links=cross_edges[pid],
        )

    return DistributedBasinNetwork(
        partitions=partitions,
        wave_levels=wave_levels,
        global_downstream=global_downstream,
        n_global_reaches=n_global_reaches,
        n_global_hrus=len(subbasins),
    )

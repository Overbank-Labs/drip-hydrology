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

"""Deterministic multi-core hydrological parameter calibration (DDS).

Supports single-gauge and multi-gauge weighted objectives, spatial zone masks (`param@zone`),
and multiplicative spatial scaling (`param__scale`) to preserve gridded spatial heterogeneity.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any
import numpy as np

from .metrics import calculate_signatures


def _normalize_gauge_targets(
    observed_flow: np.ndarray | dict[int, Any],
    reach_idx: int | None,
) -> tuple[bool, list[tuple[int | None, np.ndarray, float]]]:
    """Normalize single-gauge or multi-gauge dict into `[(reach_idx_or_None, obs, weight), ...]`."""
    if isinstance(observed_flow, dict):
        if not observed_flow:
            raise ValueError("Multi-gauge observed_flow dict must not be empty")
        targets: list[tuple[int | None, np.ndarray, float]] = []
        total_w = 0.0
        for r_key, item in observed_flow.items():
            if isinstance(item, tuple) and len(item) == 2:
                obs_arr, w = np.asarray(item[0], dtype=np.float64), float(item[1])
            else:
                obs_arr, w = np.asarray(item, dtype=np.float64), 1.0
            if w <= 0.0:
                raise ValueError(f"Gauge weight for reach {r_key} must be positive, got {w}")
            targets.append((int(r_key), obs_arr, w))
            total_w += w
        targets = [(r, o, w / total_w) for r, o, w in targets]
        return True, targets
    return False, [(reach_idx, np.asarray(observed_flow, dtype=np.float64), 1.0)]


def _score_targets(
    res: Any,
    targets: list[tuple[int | None, np.ndarray, float]],
    metric: str,
    area_scale: float,
    batch_idx: int | None = None,
) -> tuple[float, dict[int | None, dict[str, float]]]:
    total = 0.0
    per_gauge: dict[int | None, dict[str, float]] = {}
    for r_idx, obs, weight in targets:
        if batch_idx is None:
            if r_idx is not None and "reach_streamflow_m3_s" in res:
                sim_q = res["reach_streamflow_m3_s"][:, r_idx] * area_scale
            else:
                sim_q = res["streamflow_m3_s"] * area_scale
        else:
            if r_idx is not None and "reach_streamflow_m3_s" in res:
                sim_q = res["reach_streamflow_m3_s"][batch_idx, :, r_idx] * area_scale
            else:
                sim_q = res["streamflow_m3_s"][batch_idx] * area_scale
        sigs = calculate_signatures(sim_q, obs)
        per_gauge[r_idx] = sigs
        total += weight * sigs.get(metric, -999.0)
    return float(total), per_gauge


def calibrate(
    model: Any,
    precip_mm: np.ndarray,
    temp_c: np.ndarray,
    observed_flow: np.ndarray | dict[int, Any],
    solar_rad: np.ndarray | None = None,
    vapor_press: np.ndarray | None = None,
    wind_speed: np.ndarray | None = None,
    pet: np.ndarray | None = None,
    months: np.ndarray | None = None,
    temp_min: np.ndarray | None = None,
    temp_max: np.ndarray | None = None,
    timestamps: Any = None,
    reach_inflows: Any = None,
    reach_diversions: Any = None,
    reservoir_releases: Any = None,
    parameter_bounds: dict[str, tuple[float, float]] | None = None,
    initial_values: dict[str, float] | None = None,
    zone_masks: dict[str, np.ndarray] | None = None,
    max_evals: int = 250,
    metric: str = "kge",
    area_scale: float = 1.0,
    seed: int = 42,
    reach_idx: int | None = None,
    workers: int = 1,
    num_threads: int | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Calibrate model parameters using Dynamically Dimensioned Search (DDS).

    Supports:
      - **Single-gauge** (`observed_flow: np.ndarray`, optional `reach_idx`) or **multi-gauge**
        (`observed_flow: {reach_idx: obs_array}` or `{reach_idx: (obs_array, weight)}`).
      - **Spatial zone parameters**: pass `zone_masks={"north": bool_mask, ...}` and bound keys
        like `"vic_b_infilt@north": (0.05, 0.50)`.
      - **Spatial multiplicative scaling**: bound keys ending in `"__scale"` (e.g.
        `"vic_b_infilt__scale": (0.5, 2.0)`) scale each HRU's baseline value proportionally,
        preserving spatial parameter patterns.
      - **Multi-core execution**: evaluates batches via native Rust `model.run_batch()` when
        applicable, or GIL-released `ThreadPoolExecutor` for spatial/custom parameters.
    """
    rng = np.random.default_rng(seed)

    if parameter_bounds is None:
        parameter_bounds = {
            "canopy_max_storage_mm": (1.0, 8.0),
            "vic_b_infilt": (0.02, 0.70),
            "linear_interflow_k": (0.005, 0.20),
            "arno_d1": (2.0, 40.0),
            "arno_d2": (0.15, 0.85),
            "baseflow_k": (0.002, 0.08),
            "karst_conduit_k": (0.02, 0.40),
            "karst_exchange_k": (0.005, 0.20),
        }

    is_multi_gauge, targets = _normalize_gauge_targets(observed_flow, reach_idx)

    param_names = list(parameter_bounds.keys())
    lows = np.array([parameter_bounds[k][0] for k in param_names], dtype=np.float64)
    highs = np.array([parameter_bounds[k][1] for k in param_names], dtype=np.float64)

    if initial_values:
        current_x = np.array([
            float(initial_values.get(k, (lows[i] + highs[i]) / 2.0))
            for i, k in enumerate(param_names)
        ], dtype=np.float64)
    else:
        current_x = (lows + highs) / 2.0
    best_x = current_x.copy()

    is_grid = getattr(model, "grid_shape", None) is not None
    has_spatial_keys = any("@" in k or k.endswith("__scale") for k in param_names)

    # Snapshot baseline HRU spatial arrays for any `@zone` or `__scale` parameter keys
    n_hrus = len(model.swe) if hasattr(model, "swe") else 1
    active_indices = getattr(model, "active_indices", None)
    grid_shape = getattr(model, "grid_shape", None)

    norm_zone_masks: dict[str, np.ndarray] = {}
    if zone_masks:
        for z_name, z_mask in zone_masks.items():
            z_arr = np.asarray(z_mask, dtype=bool)
            if grid_shape is not None and z_arr.ndim == 2 and z_arr.shape == tuple(grid_shape):
                flat = z_arr.ravel()
                if active_indices is not None:
                    norm_zone_masks[z_name] = flat[np.asarray(active_indices, dtype=np.intp)]
                else:
                    norm_zone_masks[z_name] = flat
            elif z_arr.ndim == 1 and len(z_arr) == n_hrus:
                norm_zone_masks[z_name] = z_arr
            else:
                raise ValueError(
                    f"zone_masks['{z_name}'] shape {z_arr.shape} does not match model HRUs ({n_hrus}) or grid {grid_shape}"
                )

    base_spatial_arrays: dict[str, np.ndarray] = {}
    if has_spatial_keys:
        for k in param_names:
            base_name = k[:-7] if k.endswith("__scale") else (k.split("@", 1)[0] if "@" in k else None)
            if base_name and base_name not in base_spatial_arrays:
                base_spatial_arrays[base_name] = np.array(
                    [model.get_hru_param(i, base_name) for i in range(n_hrus)],
                    dtype=np.float64,
                )

    def apply_candidate(m_inst: Any, x_vec: np.ndarray) -> None:
        if not has_spatial_keys:
            for k, v in zip(param_names, x_vec):
                m_inst.set_param(k, float(v))
            return

        # Group spatial overrides per base parameter so multiple zones & scales compose cleanly
        working_arrays: dict[str, np.ndarray] = {}
        for k, v in zip(param_names, x_vec):
            val = float(v)
            if k.endswith("__scale"):
                base_name = k[:-7]
                arr = working_arrays.setdefault(base_name, base_spatial_arrays[base_name].copy())
                arr *= val
            elif "@" in k:
                base_name, z_name = k.split("@", 1)
                if z_name not in norm_zone_masks:
                    raise KeyError(f"Zone '{z_name}' in parameter '{k}' not found in zone_masks")
                arr = working_arrays.setdefault(base_name, base_spatial_arrays[base_name].copy())
                arr[norm_zone_masks[z_name]] = val
            else:
                m_inst.set_param(k, val)

        for base_name, arr in working_arrays.items():
            m_inst.set_param(base_name, arr)

    common_kwargs: dict[str, Any] = {
        "solar_rad": solar_rad,
        "vapor_press": vapor_press,
        "wind_speed": wind_speed,
        "pet": pet,
        "months": months,
        "temp_min": temp_min,
        "temp_max": temp_max,
    }
    if timestamps is not None:
        common_kwargs["timestamps"] = timestamps
    if reach_inflows is not None:
        common_kwargs["reach_inflows"] = reach_inflows
    if reach_diversions is not None:
        common_kwargs["reach_diversions"] = reach_diversions
    if reservoir_releases is not None:
        common_kwargs["reservoir_releases"] = reservoir_releases

    def eval_candidate_on_model(
        m_inst: Any, x_vec: np.ndarray, threads: int | None = None
    ) -> float:
        m_inst.reset()
        apply_candidate(m_inst, x_vec)
        run_kwargs = dict(common_kwargs)
        if is_grid:
            run_kwargs["return_grids"] = False
        if threads is not None:
            run_kwargs["num_threads"] = threads
        res = m_inst.run(precip_mm, temp_c, **run_kwargs)
        score, _ = _score_targets(res, targets, metric, area_scale)
        return score

    best_score = eval_candidate_on_model(model, best_x, threads=num_threads)

    def perturb_candidate(base: np.ndarray, step: int) -> np.ndarray:
        p = 1.0 - (np.log(step) / np.log(max_evals)) if max_evals > 1 else 1.0
        mask = rng.random(len(param_names)) < p
        if not np.any(mask):
            mask[rng.integers(0, len(param_names))] = True

        candidate_x = base.copy()
        sigma = 0.2 * (highs - lows)
        perturb = rng.normal(0.0, sigma)
        candidate_x[mask] += perturb[mask]

        for i in range(len(param_names)):
            if candidate_x[i] < lows[i]:
                candidate_x[i] = lows[i] + (lows[i] - candidate_x[i])
                if candidate_x[i] > highs[i]:
                    candidate_x[i] = lows[i]
            elif candidate_x[i] > highs[i]:
                candidate_x[i] = highs[i] - (candidate_x[i] - highs[i])
                if candidate_x[i] < lows[i]:
                    candidate_x[i] = highs[i]
        return candidate_x

    step = 1
    if workers > 1:
        if hasattr(model, "run_batch") and not has_spatial_keys:
            while step <= max_evals:
                batch_size = min(workers, max_evals - step + 1)
                candidates = [perturb_candidate(best_x, step + i) for i in range(batch_size)]
                param_dicts = [
                    {k: float(v) for k, v in zip(param_names, c_x)} for c_x in candidates
                ]
                batch_res = model.run_batch(
                    param_dicts,
                    precip_mm,
                    temp_c,
                    num_threads=num_threads,
                    **common_kwargs,
                )
                for i, c_x in enumerate(candidates):
                    sc, _ = _score_targets(batch_res, targets, metric, area_scale, batch_idx=i)
                    if sc > best_score:
                        best_score = sc
                        best_x = c_x.copy()
                step += batch_size
        else:
            from ._drip import get_num_threads

            budget = num_threads if num_threads is not None else get_num_threads()
            inner_threads = max(1, budget // workers)
            clones = [model.clone() for _ in range(workers)]
            with ThreadPoolExecutor(max_workers=workers) as pool:
                while step <= max_evals:
                    batch_size = min(workers, max_evals - step + 1)
                    candidates = [perturb_candidate(best_x, step + i) for i in range(batch_size)]
                    futures = [
                        pool.submit(eval_candidate_on_model, clones[i], candidates[i], inner_threads)
                        for i in range(batch_size)
                    ]
                    scores = [f.result() for f in futures]
                    for c_x, sc in zip(candidates, scores):
                        if sc > best_score:
                            best_score = sc
                            best_x = c_x.copy()
                    step += batch_size
    else:
        for s in range(1, max_evals + 1):
            cand = perturb_candidate(best_x, s)
            score = eval_candidate_on_model(model, cand, threads=num_threads)
            if score > best_score:
                best_score = score
                best_x = cand.copy()

    best_params = {k: float(v) for k, v in zip(param_names, best_x)}

    model.reset()
    apply_candidate(model, best_x)
    final_kwargs = dict(common_kwargs)
    if num_threads is not None:
        final_kwargs["num_threads"] = num_threads
    final_res = model.run(precip_mm, temp_c, **final_kwargs)

    final_score, per_gauge_metrics = _score_targets(final_res, targets, metric, area_scale)
    if is_multi_gauge:
        summary: dict[str, Any] = {
            "best_score": float(best_score),
            "final_score": float(final_score),
            "gauge_metrics": per_gauge_metrics,
            "metrics": next(iter(per_gauge_metrics.values())),
            "streamflow_m3_s": final_res["streamflow_m3_s"] * area_scale,
            "reach_streamflow_m3_s": final_res["reach_streamflow_m3_s"] * area_scale,
        }
    else:
        r0 = targets[0][0]
        sim_q = (
            final_res["reach_streamflow_m3_s"][:, r0] * area_scale
            if r0 is not None and "reach_streamflow_m3_s" in final_res
            else final_res["streamflow_m3_s"] * area_scale
        )
        summary = {
            "best_score": float(best_score),
            "metrics": per_gauge_metrics[r0],
            "streamflow_m3_s": sim_q,
        }

    return best_params, summary

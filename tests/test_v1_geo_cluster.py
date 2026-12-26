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

"""Tests for v1.0 Phase 4: drip.io, drip.geo (xarray + chunked time streaming), and drip.cluster (zero-MPI sub-basin DAG partitioner)."""

from concurrent.futures import Future
import numpy as np
import pytest
import xarray as xr

import drip


def test_geo_xarray_grid_and_chunked_streaming_bit_identical():
    """drip.geo.grid_model_from_xarray & run_xarray handle CF units, coords, and bit-identical chunk streaming."""
    ny, nx, T = 5, 6, 16
    times = np.arange("2024-05-01", "2024-05-17", dtype="datetime64[D]")
    lats = np.linspace(40.0, 40.04, ny)
    lons = np.linspace(-111.5, -111.45, nx)

    mask = np.ones((ny, nx), dtype=bool)
    mask[0, 0] = False
    elev = np.linspace(1200.0, 2200.0, ny * nx).reshape(ny, nx)

    domain_ds = xr.Dataset(
        {
            "mask": (("lat", "lon"), mask),
            "elevation_m": (("lat", "lon"), elev),
        },
        coords={"lat": lats, "lon": lons},
        attrs={"crs": "EPSG:4326"},
    )

    model_full = drip.geo.grid_model_from_xarray(domain_ds, preset="vic")
    model_chunked = model_full.clone()

    rng = np.random.default_rng(99)
    # Supply precipitation in meters and temperature in Kelvin with CF units attrs
    precip_m = rng.uniform(0.0, 0.025, size=(T, ny, nx))
    temp_k = rng.uniform(278.0, 296.0, size=(T, ny, nx))

    forcing_ds = xr.Dataset(
        {
            "tp": (("time", "lat", "lon"), precip_m, {"units": "m"}),
            "t2m": (("time", "lat", "lon"), temp_k, {"units": "K"}),
        },
        coords={"time": times, "lat": lats, "lon": lons},
        attrs={"crs": "EPSG:4326"},
    )

    out_full = drip.geo.run_xarray(model_full, forcing_ds, time_chunk=None, return_grids=True, num_threads=2)
    out_chunked = drip.geo.run_xarray(model_chunked, forcing_ds, time_chunk=5, return_grids=True, num_threads=2)

    assert isinstance(out_full, xr.Dataset)
    assert out_full.attrs["crs"] == "EPSG:4326"
    assert out_full.attrs["cumulative_balance_error_m3"] < 1e-4
    assert out_chunked.attrs["cumulative_balance_error_m3"] < 1e-4
    assert out_full["et_mm"].dims == ("time", "lat", "lon")
    assert np.isnan(out_full["et_mm"].values[0, 0, 0])

    # Chunked streaming across time_chunk=5 must be bit-for-bit identical to unchunked run!
    np.testing.assert_array_equal(out_full["streamflow_m3_s"].values, out_chunked["streamflow_m3_s"].values)
    np.testing.assert_array_equal(out_full["et_mm"].values, out_chunked["et_mm"].values)
    np.testing.assert_array_equal(out_full["swe_mm"].values, out_chunked["swe_mm"].values)
    np.testing.assert_array_equal(out_full["soil_moisture"].values, out_chunked["soil_moisture"].values)


class _MockDaskClient:
    """Minimal duck-typed Dask Client proving backend='dask' submission/collection protocol."""

    def __init__(self) -> None:
        self.submitted = 0

    def submit(self, fn, *args, **kwargs):
        self.submitted += 1
        fut: Future = Future()
        fut.set_result(fn(*args, **kwargs))
        return fut


def test_cluster_subbasin_dag_partitioner_matches_monolithic_exactly():
    """Partitioning a 12-reach, 4-subbasin, 3-wave river DAG across threads, spawn processes,
    and Dask client must match monolithic single-model simulation across every reach.
    """
    # Topology (4 partitions, 3 waves):
    # Wave 0: Part A (reaches 0->1->2), Part B (reaches 3->4->5)
    # Wave 1: Part C (reaches 6->7->8; receives 2->6 and 5->6)
    # Wave 2: Part D (reaches 9->10->11[outlet]; receives 8->9)
    reaches = [
        {"reach_idx": 0, "downstream": 1, "length_km": 4.0, "slope": 0.003, "huc6": "A"},
        {"reach_idx": 1, "downstream": 2, "length_km": 5.0, "slope": 0.002, "huc6": "A"},
        {"reach_idx": 2, "downstream": 6, "length_km": 6.0, "slope": 0.002, "huc6": "A"},
        {"reach_idx": 3, "downstream": 4, "length_km": 4.5, "slope": 0.004, "huc6": "B"},
        {"reach_idx": 4, "downstream": 5, "length_km": 5.5, "slope": 0.003, "huc6": "B"},
        {"reach_idx": 5, "downstream": 6, "length_km": 6.0, "slope": 0.002, "huc6": "B"},
        {"reach_idx": 6, "downstream": 7, "length_km": 7.0, "slope": 0.0015, "huc6": "C"},
        {"reach_idx": 7, "downstream": 8, "length_km": 8.0, "slope": 0.0012, "huc6": "C"},
        {"reach_idx": 8, "downstream": 9, "length_km": 8.0, "slope": 0.0010, "huc6": "C"},
        {"reach_idx": 9, "downstream": 10, "length_km": 9.0, "slope": 0.0008, "huc6": "D"},
        {"reach_idx": 10, "downstream": 11, "length_km": 10.0, "slope": 0.0007, "huc6": "D"},
        {"reach_idx": 11, "downstream": None, "length_km": 12.0, "slope": 0.0005, "huc6": "D"},
    ]
    subbasins = [
        {"area_km2": 15.0 + i * 2.0, "reach_idx": i, "elevation_m": 1200.0 - i * 40.0}
        for i in range(12)
    ]

    cfg = drip.ModelConfig.from_preset("vic")
    # Monolithic baseline
    mono = drip.create_distributed_model(cfg, subbasins, reaches, preset="vic")

    # Partitioned cluster network
    net = drip.cluster.partition_distributed_basin(
        cfg, subbasins, reaches, partition_by="huc6", preset="vic"
    )
    assert len(net.wave_levels) == 3
    assert set(net.wave_levels[0]) == {"A", "B"}
    assert net.wave_levels[1] == ["C"]
    assert net.wave_levels[2] == ["D"]

    T = 25
    rng = np.random.default_rng(77)
    p = rng.uniform(0.0, 30.0, size=(T, 12))
    t = rng.uniform(4.0, 20.0, size=(T, 12))
    ts = np.arange("2024-04-01", "2024-04-26", dtype="datetime64[D]")

    mono_res = mono.run(p, t, timestamps=ts)

    # 1. Threads backend
    thr_res = net.run(p, t, timestamps=ts, backend="threads", max_workers=2)
    np.testing.assert_allclose(thr_res.reach_streamflow_m3_s, mono_res.reach_streamflow_m3_s, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(thr_res.streamflow_m3_s, mono_res.streamflow_m3_s, rtol=1e-11, atol=1e-11)
    assert thr_res.cumulative_balance_error_m3 < 1e-4

    # 2. Spawn processes backend (full pickle serialization across OS workers!)
    proc_res = net.run(p, t, timestamps=ts, backend="processes", max_workers=2, threads_per_worker=1)
    np.testing.assert_allclose(proc_res.reach_streamflow_m3_s, mono_res.reach_streamflow_m3_s, rtol=1e-11, atol=1e-11)

    # 3. Dask client backend
    mock_client = _MockDaskClient()
    dask_res = net.run(p, t, timestamps=ts, backend="dask", client=mock_client, threads_per_worker=1)
    assert mock_client.submitted == 4
    np.testing.assert_allclose(dask_res.streamflow_m3_s, mono_res.streamflow_m3_s, rtol=1e-11, atol=1e-11)


def test_cluster_partitioner_rejects_inter_partition_cycle():
    # Reach 0 (A) -> Reach 1 (B) -> Reach 2 (A) creates a cycle between partitions A <-> B!
    reaches = [
        {"reach_idx": 0, "downstream": 1, "part": "A"},
        {"reach_idx": 1, "downstream": 2, "part": "B"},
        {"reach_idx": 2, "downstream": None, "part": "A"},
    ]
    subbasins = [{"area_km2": 10.0, "reach_idx": i} for i in range(3)]
    with pytest.raises(ValueError, match="Cycle detected"):
        drip.cluster.partition_distributed_basin(
            drip.ModelConfig.from_preset("vic"), subbasins, reaches, partition_by="part", preset="vic"
        )

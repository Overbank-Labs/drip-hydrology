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

"""Tests for intra-model Rayon multithreading, run_batch ensembles, GIL release, and cluster pickling."""

from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp
import pickle

import numpy as np
import pytest

import drip


def _worker_run_pickled(args: tuple[bytes, np.ndarray, np.ndarray]) -> np.ndarray:
    """Top-level function for multiprocessing 'spawn' worker test (mirrors Dask/Ray/Spark)."""
    model_bytes, precip, temp = args
    model = pickle.loads(model_bytes)
    out = model.run(precip, temp, return_grids=False, num_threads=1)
    return out["streamflow_m3_s"]


def test_thread_budget_controls():
    orig = drip.get_num_threads()
    avail = drip.available_threads()
    assert avail >= 1
    assert orig >= 1

    try:
        drip.set_num_threads(1)
        assert drip.get_num_threads() == 1

        drip.set_num_threads(2)
        assert drip.get_num_threads() == 2

        drip.set_num_threads(None)
        assert drip.get_num_threads() == avail
    finally:
        drip.set_num_threads(None)


def test_multithreaded_grid_determinism_with_overland_and_darcy():
    """Large 2D grid with D8 overland cascade + lateral Darcy must be bit-identical for 1 vs 4 threads."""
    ny, nx = 24, 24  # 576 cells (> PAR_HRU_THRESHOLD)
    mask = np.ones((ny, nx), dtype=bool)
    mask[0, 0] = False  # Include inactive masked cell

    # All cells drain south (D8 code 4) until bottom row (code 0)
    flow_dir = np.full((ny, nx), 4, dtype=np.int32)
    flow_dir[-1, :] = 0
    elev = np.tile(np.linspace(1500.0, 900.0, ny)[:, None], (1, nx))

    cfg = drip.ModelConfig.from_preset("vic")
    cfg = drip.ModelConfig(
        **{**{k: v for k, v in cfg.to_dict().items() if k != "dt_seconds"}, "transform": "kinematic_wave", "lateral_gw": "darcy_network"},
        dt_seconds=86400.0,
    )

    model_1 = drip.create_grid_model(
        shape=(ny, nx),
        dx_m=500.0,
        dy_m=500.0,
        config=cfg,
        preset="vic",
        mask=mask,
        elevation_m=elev,
        flow_dir=flow_dir,
        lateral_gw=True,
    )
    model_4 = model_1.clone()

    rng = np.random.default_rng(7)
    t_steps = 15
    precip = rng.uniform(0.0, 25.0, size=(t_steps, ny, nx))
    temp = rng.uniform(2.0, 18.0, size=(t_steps, ny, nx))

    out_1 = model_1.run(precip, temp, return_grids=True, num_threads=1)
    out_4 = model_4.run(precip, temp, return_grids=True, num_threads=4)

    assert out_1["cumulative_balance_error_m3"] < 1e-4
    assert out_4["cumulative_balance_error_m3"] < 1e-4

    np.testing.assert_array_equal(out_1["streamflow_m3_s"], out_4["streamflow_m3_s"])
    np.testing.assert_array_equal(out_1["mean_swe_mm"], out_4["mean_swe_mm"])
    np.testing.assert_array_equal(out_1["mean_soil_moisture"], out_4["mean_soil_moisture"])
    np.testing.assert_array_equal(out_1["et_mm"], out_4["et_mm"])
    np.testing.assert_array_equal(out_1["overland_flow_mm"], out_4["overland_flow_mm"])
    assert np.isnan(out_4["et_mm"][0, 0, 0])

    # return_grids=False fast path matches return_grids=True identically
    model_fast = model_1.clone()
    model_fast.reset()
    out_fast = model_fast.run(precip, temp, return_grids=False, num_threads=4)
    np.testing.assert_array_equal(out_1["streamflow_m3_s"], out_fast["streamflow_m3_s"])
    np.testing.assert_array_equal(out_1["mean_swe_mm"], out_fast["mean_swe_mm"])
    assert "et_mm" not in out_fast


def test_run_batch_matches_sequential_and_preserves_base_model():
    """Native Rust Rayon run_batch must match sequential runs and leave base model untouched."""
    ny, nx = 16, 16
    base = drip.create_grid_model(shape=(ny, nx), dx_m=1000.0, dy_m=1000.0, preset="vic")
    orig_b = base.get_hru_param(0, "vic_b_infilt")

    t_steps = 20
    precip = np.full((t_steps, ny, nx), 12.0, dtype=np.float64)
    temp = np.full((t_steps, ny, nx), 10.0, dtype=np.float64)

    param_sets = [
        {"vic_b_infilt": 0.05, "arno_d1": 8.0},
        {"vic_b_infilt": 0.20, "arno_d1": 15.0},
        {"vic_b_infilt": 0.45, "arno_d1": 25.0},
        {"vic_b_infilt": 0.65, "arno_d1": 5.0},
        {"vic_b_infilt": 0.12},  # Different key subset must not inherit previous member's arno_d1!
    ]

    batch = base.run_batch(param_sets, precip, temp, num_threads=4)
    assert batch["streamflow_m3_s"].shape == (len(param_sets), t_steps)
    assert batch["reach_streamflow_m3_s"].shape == (len(param_sets), t_steps, 1)
    assert np.all(batch["cumulative_balance_error_m3"] < 1e-4)

    # Base model must remain unmodified
    assert base.get_hru_param(0, "vic_b_infilt") == orig_b

    # Compare every batch member against independent single-model run
    for i, pset in enumerate(param_sets):
        m = base.clone()
        m.reset()
        m.set_params(pset)
        single = m.run(precip, temp, return_grids=False, num_threads=1)
        np.testing.assert_allclose(batch["streamflow_m3_s"][i], single["streamflow_m3_s"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(batch["mean_swe_mm"][i], single["mean_swe_mm"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(batch["mean_soil_moisture"][i], single["mean_soil_moisture"], rtol=0, atol=1e-12)

    # Error handling for bad parameter name or non-finite value
    with pytest.raises(KeyError):
        base.run_batch([{"not_a_param": 1.0}], precip, temp)
    with pytest.raises(ValueError):
        base.run_batch([{"vic_b_infilt": float("nan")}], precip, temp)


def test_gil_free_concurrent_step_threads():
    """Model.step() releases the GIL and executes safely across concurrent Python threads."""
    base = drip.create_grid_model(shape=(14, 14), dx_m=500.0, dy_m=500.0, preset="vic")
    clones = [base.clone() for _ in range(4)]

    def run_steps(m: drip.Model) -> list[float]:
        out = []
        for day in range(10):
            r = m.step(10.0 + day, 12.0, num_threads=1)
            out.append(r["outlet_streamflow_m3_s"])
        return out

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run_steps, clones))

    for res in results[1:]:
        np.testing.assert_array_equal(results[0], res)


def test_pickle_and_multiprocessing_spawn_cluster_readiness():
    """ModelConfig and gridded/distributed Models must round-trip via pickle and run across spawn workers."""
    cfg = drip.ModelConfig.from_preset("wflow_sbm")
    cfg_rt = pickle.loads(pickle.dumps(cfg))
    assert cfg_rt.to_dict() == cfg.to_dict()

    ny, nx = 8, 8
    mask = np.ones((ny, nx), dtype=bool)
    mask[0, 0] = False
    flow_dir = np.full((ny, nx), 4, dtype=np.int32)
    flow_dir[-1, :] = 0

    model = drip.create_grid_model(
        shape=(ny, nx),
        dx_m=1000.0,
        dy_m=1000.0,
        preset="wflow_sbm",
        mask=mask,
        flow_dir=flow_dir,
    )
    model.set_param("f_kv_decay_m", 1.75)

    # Advance 2 steps to verify mid-run state + initial snapshot both survive pickling
    model.step(15.0, 10.0)
    model.step(5.0, 12.0)

    payload = pickle.dumps(model)
    restored = pickle.loads(payload)
    assert restored.grid_shape == (ny, nx)
    assert restored.get_hru_param(0, "f_kv_decay_m") == pytest.approx(1.75)

    precip = np.full((12, ny, nx), 14.0, dtype=np.float64)
    temp = np.full((12, ny, nx), 11.0, dtype=np.float64)

    # Compare continued run from mid-state
    q_orig = model.run(precip, temp, return_grids=False, num_threads=1)["streamflow_m3_s"]
    q_restored = restored.run(precip, temp, return_grids=False, num_threads=1)["streamflow_m3_s"]
    np.testing.assert_array_equal(q_orig, q_restored)

    # Verify reset() after unpickling still restores the snapshotted initial state!
    model.reset()
    restored.reset()
    q_orig_reset = model.run(precip, temp, return_grids=False, num_threads=1)["streamflow_m3_s"]
    q_restored_reset = restored.run(precip, temp, return_grids=False, num_threads=1)["streamflow_m3_s"]
    np.testing.assert_array_equal(q_orig_reset, q_restored_reset)

    # Execute across separate OS processes via 'spawn' (identical to Dask / Ray / Spark serialization)
    model.reset()
    spawn_payload = pickle.dumps(model)
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=2) as pool:
        worker_outputs = pool.map(
            _worker_run_pickled,
            [(spawn_payload, precip, temp), (spawn_payload, precip, temp)],
        )
    np.testing.assert_array_equal(worker_outputs[0], q_orig_reset)
    np.testing.assert_array_equal(worker_outputs[1], q_orig_reset)


def test_calibration_uses_run_batch_and_config_num_threads():
    """Verify multi-worker calibration and declarative [simulation].num_threads execute cleanly."""
    model = drip.Model.from_preset("vic")
    t_steps = 30
    precip = np.linspace(0.0, 20.0, t_steps)
    temp = np.full(t_steps, 12.0)

    truth_model = model.clone()
    truth_model.set_param("vic_b_infilt", 0.35)
    obs = truth_model.run(precip, temp, num_threads=1)["streamflow_m3_s"]

    best_params, info = drip.calibrate(
        model,
        precip,
        temp,
        obs,
        parameter_bounds={"vic_b_infilt": (0.05, 0.60)},
        max_evals=16,
        workers=4,
        num_threads=2,
        seed=42,
    )
    assert "vic_b_infilt" in best_params
    assert info["metrics"]["kge"] > 0.8

    # Declarative config [simulation] num_threads
    cfg = {
        "preset": "vic",
        "simulation": {"num_threads": 2},
        "forcings": {"source": "design_storm", "total_depth_mm": 40.0, "duration_hours": 24.0},
    }
    res = drip.run_from_config(cfg)
    assert len(res["results"]["streamflow_m3_s"]) > 0

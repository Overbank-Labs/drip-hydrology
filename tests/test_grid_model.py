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

"""Unit and integration tests for gridded hydrologic modeling with [T, y, x] I/O."""

from pathlib import Path
import numpy as np
import pytest
import drip


def test_create_grid_model_basic():
    ny, nx = 4, 5
    model = drip.create_grid_model(
        shape=(ny, nx),
        dx_m=500.0,
        dy_m=500.0,
        preset="vic",
    )
    assert model.grid_shape == (ny, nx)
    assert len(model.active_indices) == 20
    assert len(model.active_mask) == 20


def test_grid_3d_inputs_and_outputs():
    ny, nx = 3, 4
    n_steps = 6

    model = drip.create_grid_model(
        shape=(ny, nx),
        dx_m=1000.0,
        dy_m=1000.0,
        preset="vic",
    )

    # 3D forcings [T, ny, nx]
    p_3d = np.zeros((n_steps, ny, nx), dtype=np.float64)
    p_3d[1, :, :] = 25.0
    p_3d[2, :, :] = 10.0

    t_3d = np.full((n_steps, ny, nx), 16.0, dtype=np.float64)

    res = model.run(precip_mm=p_3d, temp_c=t_3d)

    # Check output shapes
    for key in [
        "et_mm",
        "surface_runoff_mm",
        "overland_flow_mm",
        "overland_storage_mm",
        "swe_mm",
        "soil_moisture",
        "recharge_mm",
    ]:
        assert key in res, f"Missing output key: {key}"
        assert res[key].shape == (n_steps, ny, nx), f"Shape mismatch for {key}: expected {(n_steps, ny, nx)}, got {res[key].shape}"
        assert not np.any(np.isnan(res[key])), f"NaN found in unmasked grid output: {key}"

    # Basin-wide hydrograph
    assert "streamflow_m3_s" in res
    assert res["streamflow_m3_s"].shape == (n_steps,)
    assert res["cumulative_balance_error_m3"] < 1e-4


def test_grid_with_mask_nan_handling():
    ny, nx = 4, 4
    mask = np.ones((ny, nx), dtype=bool)
    mask[0, 0] = False
    mask[0, 1] = False
    mask[3, 3] = False

    model = drip.create_grid_model(
        shape=(ny, nx),
        dx_m=1000.0,
        dy_m=1000.0,
        mask=mask,
        preset="vic",
    )

    assert len(model.active_indices) == 13

    p = np.array([0.0, 30.0, 10.0, 0.0])
    t = np.array([15.0, 14.0, 12.0, 16.0])

    res = model.run(precip_mm=p, temp_c=t)

    # Verify inactive cells are NaN in 3D outputs
    for key in ["et_mm", "surface_runoff_mm", "overland_flow_mm", "soil_moisture"]:
        arr = res[key]
        assert arr.shape == (4, ny, nx)
        assert np.isnan(arr[:, 0, 0]).all()
        assert np.isnan(arr[:, 0, 1]).all()
        assert np.isnan(arr[:, 3, 3]).all()
        # Active cells must be finite numbers
        assert not np.isnan(arr[:, 1, 1]).any()
        assert not np.isnan(arr[:, 2, 2]).any()

    assert res["cumulative_balance_error_m3"] < 1e-4


def test_kinematic_wave_overland_flow_cascade():
    # 1 row, 4 columns: water flows west to east: cell 0 -> cell 1 -> cell 2 -> cell 3 -> outlet
    ny, nx = 1, 4
    # D8 code 1 = East
    flow_dir = np.array([[1, 1, 1, 0]], dtype=np.int32)
    slope = np.array([[0.02, 0.02, 0.02, 0.02]], dtype=np.float64)

    model = drip.create_grid_model(
        shape=(ny, nx),
        dx_m=100.0,
        dy_m=100.0,
        slope=slope,
        flow_dir=flow_dir,
        preset="vic",
    )

    # Rainfall only on upstream cell (0, 0)
    n_steps = 5
    p_3d = np.zeros((n_steps, ny, nx), dtype=np.float64)
    p_3d[0, 0, 0] = 50.0  # 50 mm storm on cell 0

    t_3d = np.full((n_steps, ny, nx), 18.0)

    res = model.run(precip_mm=p_3d, temp_c=t_3d)

    # In step 0, cell 0 generates runoff which routes to cell 1 as run-on
    assert res["surface_runoff_mm"][0, 0, 0] > 0.0
    # Over time, water cascades through cells 1, 2, 3
    total_overland_drained = np.sum(res["overland_flow_mm"])
    assert total_overland_drained > 0.0
    assert res["cumulative_balance_error_m3"] < 1e-4


def test_land_cover_change_evaluation():
    ny, nx = 4, 4
    forest_cover = np.full((ny, nx), "forest")

    model_forest = drip.create_grid_model(
        shape=(ny, nx),
        dx_m=500.0,
        dy_m=500.0,
        land_cover=forest_cover,
        preset="vic",
    )

    # Urbanized land cover: 50% urban
    urban_cover = np.full((ny, nx), "forest")
    urban_cover[:2, :] = "urban"

    model_urban = drip.create_grid_model(
        shape=(ny, nx),
        dx_m=500.0,
        dy_m=500.0,
        land_cover=urban_cover,
        preset="vic",
    )

    p = np.array([0.0, 30.0, 5.0, 0.0])
    t = np.array([20.0, 18.0, 22.0, 25.0])

    res_forest = model_forest.run(precip_mm=p, temp_c=t)
    res_urban = model_urban.run(precip_mm=p, temp_c=t)

    # Urban landscape should generate far more surface runoff and overland flow
    total_q_forest = np.sum(res_forest["surface_runoff_mm"])
    total_q_urban = np.sum(res_urban["surface_runoff_mm"])
    assert total_q_urban > total_q_forest, f"Urban runoff ({total_q_urban}) must exceed forest ({total_q_forest})"

    total_ov_forest = np.sum(res_forest["overland_flow_mm"])
    total_ov_urban = np.sum(res_urban["overland_flow_mm"])
    assert total_ov_urban > total_ov_forest, f"Urban overland flow ({total_ov_urban}) must exceed forest ({total_ov_forest})"

    # Test applying land cover dynamically in-place
    drip.apply_land_cover(model_forest, urban_cover)
    model_forest.reset()
    res_modified = model_forest.run(precip_mm=p, temp_c=t)
    assert np.isclose(np.sum(res_modified["surface_runoff_mm"]), total_q_urban, rtol=1e-5)


def test_grid_step_method_2d():
    ny, nx = 3, 3
    model = drip.create_grid_model(shape=(ny, nx), dx_m=500.0, dy_m=500.0, preset="vic")

    # Step with 2D precipitation
    p_grid = np.array([
        [10.0, 20.0, 15.0],
        [5.0, 30.0, 8.0],
        [12.0, 18.0, 22.0],
    ])
    t_grid = np.full((ny, nx), 15.0)

    out = model.step(precip_mm=p_grid, temp_c=t_grid)

    assert out["surface_runoff_mm"].shape == (ny, nx)
    assert out["overland_flow_mm"].shape == (ny, nx)
    assert out["et_mm"].shape == (ny, nx)
    assert out["soil_moisture"].shape == (ny, nx)
    assert out["mass_balance_error_m3"] < 1e-6


def test_declarative_grid_config(tmp_path: Path):
    cfg_toml = """
    preset = "vic"

    [domain]
    type = "grid"
    shape = [3, 4]
    dx_m = 500.0
    dy_m = 500.0
    lateral_gw = true

    [physics]
    dt_seconds = 86400.0
    transform = "kinematic_wave"

    [params]
    canopy_max_storage_mm = 5.0
    vic_b_infilt = 0.20

    [forcings]
    source = "design_storm"
    storm_type = "scs_type_ii"
    total_depth_mm = 60.0
    duration_hours = 24.0
    dt_seconds = 86400.0
    """
    cfg_file = tmp_path / "grid_model.toml"
    cfg_file.write_text(cfg_toml, encoding="utf-8")

    res = drip.run_from_config(cfg_file)
    assert res["model"].grid_shape == (3, 4)
    assert res["results"]["et_mm"].shape[1:] == (3, 4)
    assert res["results"]["cumulative_balance_error_m3"] < 1e-4


def test_grid_multi_reach_routing():
    ny, nx = 2, 3
    # 2 reaches: reach 0 flows to reach 1 (outlet)
    cell_to_reach = np.array([
        [0, 0, 1],
        [0, 1, 1],
    ])
    downstream = [1, None]
    lens = [5000.0, 6000.0]
    widths = [15.0, 20.0]
    slopes = [0.005, 0.002]

    model = drip.create_grid_model(
        shape=(ny, nx),
        dx_m=1000.0,
        dy_m=1000.0,
        cell_to_reach=cell_to_reach,
        downstream_reaches=downstream,
        reach_lengths_m=lens,
        reach_widths_m=widths,
        reach_slopes=slopes,
        preset="vic",
    )

    p = np.array([10.0, 20.0, 0.0])
    t = np.array([15.0, 14.0, 16.0])

    # Run with return_grids=False (fast calibration mode)
    out_fast = model.run(p, t, return_grids=False)
    assert "reach_streamflow_m3_s" in out_fast
    assert out_fast["reach_streamflow_m3_s"].shape == (3, 2)
    assert "streamflow_m3_s" in out_fast
    assert "et_mm" not in out_fast  # Grids skipped

    # Run with return_grids=True
    model.reset()
    out_full = model.run(p, t, return_grids=True)
    assert "et_mm" in out_full
    assert out_full["et_mm"].shape == (3, ny, nx)
    assert "reach_streamflow_m3_s" in out_full
    assert out_full["reach_streamflow_m3_s"].shape == (3, 2)


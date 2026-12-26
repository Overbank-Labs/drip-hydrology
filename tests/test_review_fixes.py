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

"""Regression tests for security, FFI hardening, preset parity, and hydrology physics fixes."""

from pathlib import Path
import numpy as np
import pytest
import drip
from drip.config import (
    build_from_config,
    fetch_nhdplus_hydrography,
    fetch_openmeteo_weather,
    fetch_usgs_flow,
    load_forcings,
    run_from_config,
)
from drip.mcp import handle_request


def test_preset_defaults_propagate_across_distributed_grid_and_config(tmp_path: Path):
    # Wflow SBM preset must retain 4 soil layers and feddes_reduction_flag=True everywhere
    lumped_cfg = tmp_path / "wflow_lumped.toml"
    lumped_cfg.write_text('preset = "wflow_sbm"\n', encoding="utf-8")
    m_lumped = build_from_config(lumped_cfg)
    assert len(m_lumped.soil_moisture) == 4
    assert m_lumped.get_hru_param(0, "feddes_reduction_flag") == 1.0

    subbasins = [{"name": "A", "area_km2": 10.0, "reach_idx": 0}]
    reaches = [{"reach_idx": 0, "downstream": None, "length_km": 5.0}]
    m_dist = drip.create_distributed_model(preset="wflow_sbm", subbasins=subbasins, reaches=reaches)
    assert len(m_dist.soil_moisture) == 4
    assert m_dist.get_hru_param(0, "feddes_reduction_flag") == 1.0

    m_grid = drip.create_grid_model(shape=(2, 2), preset="wflow_sbm")
    assert len(m_grid.soil_moisture) == 4 * 4
    assert m_grid.get_hru_param(0, "feddes_reduction_flag") == 1.0

    # HEC-HMS preset via config retains 1 soil layer and zero antecedent groundwater
    hms_cfg = tmp_path / "hms.toml"
    hms_cfg.write_text('preset = "hec_hms"\n', encoding="utf-8")
    m_hms = build_from_config(hms_cfg)
    assert len(m_hms.soil_moisture) == 1
    assert m_hms.get_params()["baseflow_k"] == 0.0


def test_step_and_run_consistency_and_temp_min_max():
    cfg = drip.ModelConfig(et="hargreaves", dt_seconds=86400.0)
    m_step = drip.Model(cfg)
    m_run = drip.Model(cfg)

    p = np.array([0.0, 20.0, 5.0], dtype=np.float64)
    t = np.array([18.0, 16.0, 20.0], dtype=np.float64)
    tmin = np.array([10.0, 9.0, 12.0], dtype=np.float64)
    tmax = np.array([26.0, 23.0, 28.0], dtype=np.float64)

    q_step = []
    for i in range(len(p)):
        out = m_step.step(
            precip_mm=float(p[i]),
            temp_c=float(t[i]),
            month=7,
            temp_min=float(tmin[i]),
            temp_max=float(tmax[i]),
        )
        q_step.append(out["outlet_streamflow_m3_s"])

    res_run = m_run.run(p, t, months=np.array([7, 7, 7], dtype=np.uint8), temp_min=tmin, temp_max=tmax)
    assert np.allclose(q_step, res_run["streamflow_m3_s"], atol=1e-12)

    # Also verify default diurnal range consistency when temp_min/temp_max omitted
    m_step.reset()
    m_run.reset()
    q_step_def = [m_step.step(float(p[i]), float(t[i]), month=7)["outlet_streamflow_m3_s"] for i in range(len(p))]
    q_run_def = m_run.run(p, t, months=np.array([7, 7, 7], dtype=np.uint8))["streamflow_m3_s"]
    assert np.allclose(q_step_def, q_run_def, atol=1e-12)


def test_spatial_step_forwards_auxiliary_forcings():
    ny, nx = 2, 2
    m_low_rad = drip.create_grid_model(shape=(ny, nx), preset="vic")
    m_high_rad = drip.create_grid_model(shape=(ny, nx), preset="vic")

    p = np.zeros((ny, nx), dtype=np.float64)
    t = np.full((ny, nx), 22.0, dtype=np.float64)
    rad_low = np.full((ny, nx), 50.0, dtype=np.float64)
    rad_high = np.full((ny, nx), 450.0, dtype=np.float64)

    out_low = m_low_rad.step(p, t, solar_rad=rad_low, month=7)
    out_high = m_high_rad.step(p, t, solar_rad=rad_high, month=7)
    assert np.mean(out_high["et_mm"]) > np.mean(out_low["et_mm"])


def test_ffi_validation_rejects_bad_shapes_and_handles_non_contiguous():
    model = drip.Model()
    with pytest.raises(ValueError):
        drip.ModelConfig(dt_seconds=0.0)
    with pytest.raises(ValueError):
        drip.ModelConfig(dt_seconds=-10.0)

    # 0-D array must raise ValueError instead of panicking
    with pytest.raises(ValueError):
        model.run(np.array(10.0), np.array(15.0))

    # Mismatched 2D HRU column count must raise ValueError instead of panicking
    with pytest.raises(ValueError):
        model.run(np.ones((4, 3)), np.ones((4, 3)))

    # Non-contiguous sliced NumPy arrays must succeed cleanly
    big_p = np.linspace(0.0, 20.0, 20, dtype=np.float64)[::2]
    big_t = np.linspace(5.0, 15.0, 20, dtype=np.float64)[::2]
    assert not big_p.flags["C_CONTIGUOUS"]
    res = model.run(big_p, big_t)
    assert len(res["streamflow_m3_s"]) == 10
    assert res["cumulative_balance_error_m3"] < 1e-4

    # Out-of-bounds indexed set_param raises IndexError; non-finite raises ValueError
    with pytest.raises(IndexError):
        model.set_param("vic_b_infilt_99", 0.2)
    with pytest.raises(ValueError):
        model.set_param("vic_b_infilt", float("nan"))

    # Corrupted state_json must be rejected by integrity validation
    bad_json = model.state_json().replace('"dt_seconds":86400.0', '"dt_seconds":-1.0')
    with pytest.raises(ValueError):
        model.set_state_json(bad_json)


def test_non_contiguous_reach_ids_and_non_last_outlet():
    # Reaches with arbitrary non-sequential IDs where outlet (id=10) is NOT last in list
    reaches = [
        {"reach_idx": 10, "downstream": None, "length_km": 5.0},
        {"reach_idx": 20, "downstream": 10, "length_km": 8.0},
    ]
    subbasins = [
        {"name": "Lower", "area_km2": 20.0, "reach_idx": 10},
        {"name": "Upper", "area_km2": 30.0, "reach_idx": 20},
    ]
    model = drip.create_distributed_model(preset="vic", subbasins=subbasins, reaches=reaches)
    res = model.run(np.array([0.0, 25.0, 10.0]), np.array([15.0, 14.0, 16.0]))
    # Topological outlet is reach position 0 (reach_idx=10), NOT position 1
    assert np.allclose(res["streamflow_m3_s"], res["reach_streamflow_m3_s"][:, 0])
    assert res["cumulative_balance_error_m3"] < 1e-4


def test_elevation_band_lapsing_works_with_energy_balance_and_global_param():
    subbasins = [
        {
            "name": "Alpine",
            "area_km2": 50.0,
            "reach_idx": 0,
            "elevation_m": 1000.0,
            "lapse_rate_c_km": 6.5,
            "elevation_bands": [
                {"elevation_m": 500.0, "fraction": 0.5},
                {"elevation_m": 2500.0, "fraction": 0.5},
            ],
        }
    ]
    reaches = [{"reach_idx": 0, "downstream": None, "length_km": 5.0}]
    model = drip.create_distributed_model(preset="vic", subbasins=subbasins, reaches=reaches)
    assert model.get_hru_param(0, "temp_offset_c") > 0.0
    assert model.get_hru_param(1, "temp_offset_c") < -5.0

    # Setting global snow_t_thresh_c must NOT wipe out elevation band temperature offsets
    model.set_param("snow_t_thresh_c", 0.5)
    out = model.step(precip_mm=20.0, temp_c=4.0)
    assert out["swe_mm"][0] == 0.0
    assert out["swe_mm"][1] > 15.0


def test_security_rejects_pickled_npy_and_url_sql_injection(tmp_path: Path):
    # 1. Pickled object array .npy must be refused (allow_pickle=False)
    obj_arr = np.array([["forest", "urban"], ["grassland", "bare_soil"]], dtype=object)
    npy_path = tmp_path / "evil.npy"
    np.save(npy_path, obj_arr, allow_pickle=True)

    cfg = {
        "preset": "vic",
        "domain": {"type": "grid", "shape": [2, 2], "land_cover_file": str(npy_path)},
    }
    with pytest.raises(ValueError, match="pickled"):
        build_from_config(cfg)

    # 2. SQL / URL injection vectors rejected before any network call
    with pytest.raises(ValueError):
        fetch_nhdplus_hydrography("06030002' OR '1'='1")
    with pytest.raises(ValueError):
        fetch_usgs_flow("03574500&parameterCd=00065", "2023-01-01", "2023-01-05")
    with pytest.raises(ValueError):
        fetch_openmeteo_weather(95.0, -86.0, "2023-01-01", "2023-01-05")


def test_security_mcp_confines_paths_writes_and_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DRIP_MCP_ROOT", str(tmp_path))
    monkeypatch.setenv("DRIP_MCP_ALLOW_WRITES", "0")
    monkeypatch.setenv("DRIP_MCP_ALLOW_NETWORK", "0")

    # 1. Attempting to write output file via MCP is blocked by default
    resp_write = handle_request({
        "jsonrpc": "2.0",
        "id": 10,
        "method": "tools/call",
        "params": {
            "name": "drip_run_workflow",
            "arguments": {
                "config": {
                    "preset": "hec_hms",
                    "forcings": {"source": "design_storm", "total_depth_mm": 30.0},
                    "output": {"streamflow_csv": str(tmp_path / "escape.csv")},
                }
            },
        },
    })
    assert "error" in resp_write
    assert "disabled" in resp_write["error"]["message"].lower()

    # 2. Path traversal outside DRIP_MCP_ROOT is blocked
    resp_trav = handle_request({
        "jsonrpc": "2.0",
        "id": 11,
        "method": "tools/call",
        "params": {
            "name": "drip_run_workflow",
            "arguments": {"config_path": "/etc/hosts"},
        },
    })
    assert "error" in resp_trav

    # 3. Network calls via MCP are blocked by default
    resp_net = handle_request({
        "jsonrpc": "2.0",
        "id": 12,
        "method": "tools/call",
        "params": {
            "name": "drip_run_workflow",
            "arguments": {
                "config": {
                    "preset": "vic",
                    "forcings": {
                        "source": "openmeteo",
                        "lat": 34.6,
                        "lon": -86.3,
                        "start_date": "2023-01-01",
                        "end_date": "2023-01-03",
                    },
                }
            },
        },
    })
    assert "error" in resp_net
    assert "network" in resp_net["error"]["message"].lower()


def test_netcdf_dry_season_mm_not_rescaled_by_1000(tmp_path: Path):
    xr = pytest.importorskip("xarray")
    ds = xr.Dataset(
        {
            "precip_mm": ("time", np.array([0.0, 0.05, 0.4, 0.0]), {"units": "mm"}),
            "temp_c": ("time", np.array([22.0, 23.0, 21.0, 24.0]), {"units": "degC"}),
        },
        coords={"time": ["2023-07-01", "2023-07-02", "2023-07-03", "2023-07-04"]},
    )
    nc_path = tmp_path / "dry_summer.nc"
    ds.to_netcdf(nc_path)

    forcings = load_forcings({"forcings": {"source": "netcdf", "path": str(nc_path)}}, None)
    assert np.allclose(forcings["precip_mm"], [0.0, 0.05, 0.4, 0.0])
    assert np.allclose(forcings["temp_c"], [22.0, 23.0, 21.0, 24.0])

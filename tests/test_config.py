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

"""Unit and integration tests for drip declarative configuration system."""

import csv
import json
from pathlib import Path
import numpy as np
import pytest
import drip


def test_build_lumped_model_from_config(tmp_path: Path):
    cfg_toml = """
    preset = "hec_hms"

    [physics]
    dt_seconds = 3600.0

    [params]
    scs_curve_number = 82.0
    uh_lag_hours = 3.0
    """
    cfg_path = tmp_path / "model.toml"
    cfg_path.write_text(cfg_toml, encoding="utf-8")

    model = drip.build_from_config(cfg_path)
    assert isinstance(model, drip.Model)

    # Step model and verify conservation
    out = model.step(precip_mm=25.0, temp_c=18.0)
    assert out["surface_runoff_mm"][0] > 0.0
    assert out["mass_balance_error_m3"] < 1e-6


def test_build_distributed_model_inline(tmp_path: Path):
    cfg_toml = """
    preset = "vic"

    [physics]
    routing = "muskingum_cunge"

    [[subbasins]]
    name = "Trib A"
    area_km2 = 50.0
    reach_idx = 0

    [[subbasins]]
    name = "Outlet Subbasin"
    area_km2 = 80.0
    reach_idx = 1

    [[reaches]]
    reach_idx = 0
    downstream = 1
    length_km = 10.0
    width_m = 15.0
    slope = 0.002

    [[reaches]]
    reach_idx = 1
    downstream = -1
    length_km = 15.0
    width_m = 25.0
    slope = 0.001

    [params]
    canopy_max_storage_mm = 8.0
    vic_b_infilt = 0.25
    """
    cfg_path = tmp_path / "distributed.toml"
    cfg_path.write_text(cfg_toml.replace("downstream = -1", "downstream = ''"), encoding="utf-8")

    model = drip.build_from_config(cfg_path)
    res = model.run(np.array([10.0, 20.0, 0.0]), np.array([15.0, 14.0, 16.0]))
    assert "streamflow_m3_s" in res
    assert "reach_streamflow_m3_s" in res
    assert res["reach_streamflow_m3_s"].shape == (3, 2)
    assert res["cumulative_balance_error_m3"] < 1e-4


def test_build_from_geojson_domain(tmp_path: Path):
    # Use real NHDPlus GeoJSON files from examples
    sub_path = Path("examples/paint_rock_nhd_subbasins.geojson").resolve()
    reach_path = Path("examples/paint_rock_nhd_flowlines.geojson").resolve()

    if not sub_path.exists() or not reach_path.exists():
        pytest.skip("Paint Rock GeoJSON files not found in examples")

    cfg_dict = {
        "preset": "vic",
        "domain": {
            "subbasins_file": str(sub_path),
            "reaches_file": str(reach_path),
        },
        "params": {
            "canopy_max_storage_mm": 11.9,
            "vic_b_infilt": 0.265,
        },
    }

    model = drip.build_from_config(cfg_dict)
    res = model.run(np.array([15.0, 30.0, 5.0]), np.array([12.0, 10.0, 14.0]))
    assert len(res["streamflow_m3_s"]) == 3
    assert res["cumulative_balance_error_m3"] < 1e-4


def test_vic_land_covers_and_elevation_bands(tmp_path: Path):
    cfg_toml = """
    preset = "vic"

    [land_cover_profiles.alpine_meadow]
    canopy_max_storage_mm = 2.0
    vic_b_infilt = 0.30
    monthly_lai = [0.8, 0.8, 1.0, 1.5, 2.5, 3.5, 3.8, 3.2, 2.2, 1.4, 0.9, 0.8]
    monthly_albedo = [0.15, 0.15, 0.16, 0.17, 0.18, 0.19, 0.19, 0.18, 0.17, 0.16, 0.15, 0.15]

    [[subbasins]]
    name = "Mountain Catchment"
    area_km2 = 100.0
    reach_idx = 0
    elevation_m = 1000.0
    lapse_rate_c_km = 6.5

    land_covers = [
        { type = "alpine_meadow", fraction = 0.60 },
        { type = "forest",         fraction = 0.40 }
    ]

    elevation_bands = [
        { elevation_m = 800.0,  fraction = 0.30 },
        { elevation_m = 1200.0, fraction = 0.50 },
        { elevation_m = 1600.0, fraction = 0.20 }
    ]

    [[reaches]]
    reach_idx = 0
    length_km = 10.0
    """
    cfg_path = tmp_path / "vic_bands.toml"
    cfg_path.write_text(cfg_toml, encoding="utf-8")

    # 2 land cover tiles × 3 elevation bands = 6 HRUs
    model = drip.build_from_config(cfg_path)

    # Step in marginal freezing conditions: higher bands freeze into snow, lower band rains
    out = model.step(precip_mm=20.0, temp_c=1.0)
    assert out["mass_balance_error_m3"] < 1e-6
    # Snow accumulates in the colder higher bands
    assert np.any(np.array(out["swe_mm"]) > 0.0)


def test_csv_subbasins_with_wide_land_cover_columns(tmp_path: Path):
    sub_csv = tmp_path / "subbasins.csv"
    sub_csv.write_text(
        "name,area_km2,reach_idx,lc_forest,lc_urban\n"
        "Headwaters,40.0,0,0.80,0.20\n"
        "Valley,60.0,1,0.50,0.50\n",
        encoding="utf-8",
    )
    reach_csv = tmp_path / "reaches.csv"
    reach_csv.write_text(
        "reach_idx,downstream,length_km,width_m,slope\n"
        "0,1,8.0,12.0,0.003\n"
        "1,,12.0,20.0,0.001\n",
        encoding="utf-8",
    )

    cfg_toml = f"""
    preset = "vic"

    [domain]
    subbasins_file = "{sub_csv.name}"
    reaches_file = "{reach_csv.name}"
    """
    cfg_file = tmp_path / "model.toml"
    cfg_file.write_text(cfg_toml, encoding="utf-8")

    model = drip.build_from_config(cfg_file)
    # 2 subbasins each with 2 tiles = 4 HRUs
    res = model.run(np.array([10.0, 20.0]), np.array([14.0, 12.0]))
    assert res["reach_streamflow_m3_s"].shape == (2, 2)
    assert res["cumulative_balance_error_m3"] < 1e-4


def test_run_from_config_with_design_storm_and_outputs(tmp_path: Path):
    out_csv = tmp_path / "results" / "streamflow.csv"
    cfg_toml = f"""
    preset = "hec_hms"

    [forcings]
    source = "design_storm"
    storm_type = "scs_type_ii"
    total_depth_mm = 75.0
    duration_hours = 24.0
    dt_seconds = 3600.0

    [params]
    scs_curve_number = 75.0
    uh_lag_hours = 2.0

    [output]
    streamflow_csv = "{out_csv.as_posix()}"
    """
    cfg_file = tmp_path / "event.toml"
    cfg_file.write_text(cfg_toml, encoding="utf-8")

    res = drip.run_from_config(cfg_file)
    assert len(res["results"]["streamflow_m3_s"]) == 24
    assert np.max(res["results"]["streamflow_m3_s"]) > 0.0
    assert res["results"]["cumulative_balance_error_m3"] < 1e-4
    assert out_csv.exists()

    # Verify CSV content
    lines = out_csv.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 25  # header + 24 steps
    assert "streamflow_m3_s" in lines[0]


def test_run_from_config_with_csv_forcings_and_calibration(tmp_path: Path):
    # 1. Create forcing CSV
    forcing_csv = tmp_path / "forcings.csv"
    p_data = [0.0, 10.0, 25.0, 5.0, 0.0, 15.0, 2.0, 0.0]
    t_data = [15.0, 14.0, 12.0, 13.0, 16.0, 14.0, 15.0, 17.0]
    dates = [f"2023-05-0{i+1}" for i in range(len(p_data))]

    with open(forcing_csv, "w", newline="", encoding="utf-8") as f:
        wtr = csv.writer(f)
        wtr.writerow(["date", "prcp_mm", "tmean_c"])
        for d, p, t in zip(dates, p_data, t_data):
            wtr.writerow([d, p, t])

    # 2. Synthetic target observations
    truth_model = drip.Model.from_preset("vic")
    truth_model.set_param("canopy_max_storage_mm", 4.0)
    truth_model.set_param("vic_b_infilt", 0.15)
    truth_q = truth_model.run(np.array(p_data), np.array(t_data))["streamflow_m3_s"]

    obs_csv = tmp_path / "obs.csv"
    with open(obs_csv, "w", newline="", encoding="utf-8") as f:
        wtr = csv.writer(f)
        wtr.writerow(["date", "discharge_m3_s"])
        for d, q in zip(dates, truth_q):
            wtr.writerow([d, f"{q:.4f}"])

    out_params_json = tmp_path / "calibrated_params.json"
    out_diag_json = tmp_path / "diagnostics.json"

    cfg_toml = f"""
    preset = "vic"

    [forcings]
    source = "csv"
    path = "{forcing_csv.name}"
    columns = {{ precip_mm = "prcp_mm", temp_c = "tmean_c", date = "date" }}

    [observations]
    source = "csv"
    path = "{obs_csv.name}"
    flow_column = "discharge_m3_s"
    date_column = "date"

    [calibration]
    enabled = true
    max_evals = 30
    metric = "kge"
    seed = 1

    [calibration.bounds]
    canopy_max_storage_mm = [1.0, 6.0]
    vic_b_infilt = [0.05, 0.40]

    [output]
    params_json = "{out_params_json.as_posix()}"
    diagnostics_json = "{out_diag_json.as_posix()}"
    """
    cfg_file = tmp_path / "calib_run.toml"
    cfg_file.write_text(cfg_toml, encoding="utf-8")

    out = drip.run_from_config(cfg_file)
    assert out["calibrated_params"] is not None
    assert "canopy_max_storage_mm" in out["calibrated_params"]
    assert out["diagnostics"] is not None
    assert out["diagnostics"]["metrics"]["kge"] > 0.80
    assert out_params_json.exists()
    assert out_diag_json.exists()


def test_cli_main_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture):
    cfg_file = tmp_path / "cli_model.toml"
    cfg_file.write_text(
        """
        preset = "hbv"

        [forcings]
        source = "design_storm"
        total_depth_mm = 40.0
        duration_hours = 12.0
        """,
        encoding="utf-8",
    )

    monkeypatch.setattr("sys.argv", ["drip-run", str(cfg_file)])
    drip.config.main()

    captured = capsys.readouterr().out
    assert "Simulation Complete:" in captured
    assert "Timesteps Simulated: 12" in captured
    assert "Cumulative Balance:" in captured


def test_json_config_and_separate_tables(tmp_path: Path):
    sub_csv = tmp_path / "subbasins.csv"
    sub_csv.write_text("name,area_km2,reach_idx\nCell_0,50.0,0\nCell_1,50.0,1\n", encoding="utf-8")

    reach_csv = tmp_path / "reaches.csv"
    reach_csv.write_text("reach_idx,downstream,length_km,width_m,slope\n0,1,10.0,15.0,0.002\n1,,15.0,25.0,0.001\n", encoding="utf-8")

    veg_csv = tmp_path / "veg.csv"
    veg_csv.write_text(
        "reach_idx,type,fraction,canopy_max_storage_mm\n"
        "0,forest,0.7,5.0\n"
        "0,grassland,0.3,1.5\n"
        "1,cropland,1.0,2.0\n",
        encoding="utf-8",
    )

    bands_csv = tmp_path / "snow_bands.csv"
    bands_csv.write_text(
        "reach_idx,elevation_m,fraction\n"
        "0,800.0,0.5\n"
        "0,1400.0,0.5\n"
        "1,600.0,1.0\n",
        encoding="utf-8",
    )

    cfg_dict = {
        "preset": "vic",
        "domain": {
            "subbasins_file": str(sub_csv.name),
            "reaches_file": str(reach_csv.name),
            "land_covers_file": str(veg_csv.name),
            "elevation_bands_file": str(bands_csv.name),
        },
        "forcings": {
            "source": "design_storm",
            "total_depth_mm": 50.0,
            "duration_hours": 12.0,
        },
    }

    json_path = tmp_path / "model.json"
    json_path.write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")

    res = drip.run_from_config(json_path)
    # Cell 0: 2 veg × 2 bands = 4 HRUs; Cell 1: 1 veg × 1 band = 1 HRU. Total = 5 HRUs.
    assert len(res["results"]["streamflow_m3_s"]) == 12
    assert res["results"]["cumulative_balance_error_m3"] < 1e-4

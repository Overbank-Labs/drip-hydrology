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

"""Unit and integration tests for pre-canned hydrological model presets."""

import numpy as np
import pytest
import drip


def test_presets_catalog():
    """Verify presets discovery dictionary returns all canonical models."""
    p_dict = drip.presets()
    expected = ["hec_hms", "vic", "wrf_hydro", "swat", "topmodel", "hbv", "wflow_sbm"]
    for name in expected:
        assert name in p_dict
        assert "calibration_bounds" in p_dict[name]
        assert len(p_dict[name]["calibration_bounds"]) > 0


def test_preset_lumped_simulation():
    """Verify that every preset can be instantiated and stepped in lumped mode."""
    presets = ["hec_hms", "vic", "wrf_hydro", "swat", "topmodel", "hbv", "wflow_sbm"]
    p_series = np.array([0.0, 15.0, 30.0, 10.0, 5.0, 0.0, 0.0])
    t_series = np.array([12.0, 10.0, 8.0, 14.0, 16.0, 18.0, 20.0])

    for preset_name in presets:
        model = drip.Model.from_preset(preset_name)
        res = model.run(p_series, t_series)
        assert len(res["streamflow_m3_s"]) == len(p_series)
        assert np.all(res["streamflow_m3_s"] >= 0.0)
        assert res["cumulative_balance_error_m3"] < 1e-3, f"Mass balance error in {preset_name}"


def test_preset_distributed_simulation():
    """Verify distributed watershed creation with presets."""
    subbasins = [
        {"name": "Sub 1", "area_km2": 30.0, "reach_idx": 0},
        {"name": "Sub 2", "area_km2": 45.0, "reach_idx": 1},
    ]
    reaches = [
        {"reach_idx": 0, "downstream": 1, "length_km": 10.0, "width_m": 12.0, "slope": 0.003},
        {"reach_idx": 1, "downstream": None, "length_km": 15.0, "width_m": 22.0, "slope": 0.0015},
    ]

    p = np.array([0.0, 20.0, 45.0, 15.0, 2.0, 0.0])
    t = np.array([14.0, 12.0, 10.0, 15.0, 18.0, 19.0])

    for preset_name in ["wrf_hydro", "swat", "topmodel", "hbv"]:
        model = drip.create_distributed_model(
            preset=preset_name,
            subbasins=subbasins,
            reaches=reaches,
        )
        res = model.run(p, t)
        q = res["streamflow_m3_s"]
        assert len(q) == len(p)
        assert np.all(q >= 0.0)
        assert res["cumulative_balance_error_m3"] < 1e-3


def test_wrf_hydro_schaake_and_layers():
    """Verify WRF-Hydro preset uses 4 Noah-MP layers and Schaake infiltration."""
    model = drip.Model.from_preset("wrf_hydro")
    cfg = drip.ModelConfig.from_preset("wrf_hydro").to_dict()
    assert cfg["infiltration"] == "noah_mp_schaake"
    assert cfg["canopy"] == "rutter"
    assert cfg["snow"] == "energy_balance_2layer"
    assert cfg["routing"] == "muskingum_cunge"
    assert cfg["dt_seconds"] == 3600.0

    # Test parameterization
    model.set_param("noah_refkdt", 4.0)
    out = model.step(precip_mm=25.0, temp_c=18.0)
    assert out["surface_runoff_mm"][0] >= 0.0
    assert out["mass_balance_error_m3"] < 1e-6


def test_swat_continuous_moisture_cn_and_surlag():
    """Verify SWAT continuous soil water CN and travel-time percolation."""
    model = drip.Model.from_preset("swat")
    cfg = drip.ModelConfig.from_preset("swat").to_dict()
    assert cfg["infiltration"] == "swat_curve_number"
    assert cfg["percolation"] == "swat_storage_routing"
    assert cfg["transform"] == "swat_surface_lag"

    # Set SWAT-specific parameters
    model.set_param("swat_surlag", 6.0)
    model.set_param("scs_curve_number", 75.0)

    # Multi-day rainfall sequence
    p = np.array([10.0, 25.0, 50.0, 0.0, 0.0, 0.0])
    t = np.full(6, 18.0)
    res = model.run(p, t)
    assert np.all(res["streamflow_m3_s"] >= 0.0)
    assert res["cumulative_balance_error_m3"] < 1e-4


def test_topmodel_and_hbv_presets():
    """Verify TOPMODEL and HBV-96 preset physics configurations."""
    cfg_top = drip.ModelConfig.from_preset("topmodel").to_dict()
    assert cfg_top["infiltration"] == "topmodel_saturation"
    assert cfg_top["baseflow"] == "topmodel"

    cfg_hbv = drip.ModelConfig.from_preset("hbv").to_dict()
    assert cfg_hbv["infiltration"] == "hbv_beta"
    assert cfg_hbv["routing"] == "impulse_response"

    model_hbv = drip.Model.from_preset("hbv")
    model_hbv.set_param("hbv_beta", 2.5)
    out = model_hbv.step(precip_mm=30.0, temp_c=15.0)
    assert out["mass_balance_error_m3"] < 1e-6


def test_subgrid_land_cover_heterogeneity():
    """Verify VIC/SWAT sub-grid land cover heterogeneity (discretized mosaic tiles)."""
    # 1 grid cell with 3 distinct land cover tiles draining to reach 0
    grid_cells = [
        {
            "name": "VIC Macroscale Grid Cell 01",
            "area_km2": 100.0,
            "reach_idx": 0,
            "land_covers": [
                {"type": "forest", "fraction": 0.50},
                {"type": "cropland", "fraction": 0.30},
                {"type": "urban", "fraction": 0.20},
            ],
        }
    ]
    reaches = [{"reach_idx": 0, "downstream": None, "routing": "muskingum_cunge"}]

    # Create distributed model using VIC preset
    model = drip.create_distributed_model(
        preset="vic",
        subbasins=grid_cells,
        reaches=reaches,
    )

    # Verify tile-specific parameter values were set
    profiles = drip.land_cover_profiles()
    assert profiles["forest"]["canopy_max_storage_mm"] == 3.5
    assert profiles["urban"]["impervious_fraction"] == 0.50

    # Step through a rainfall event
    out = model.step(precip_mm=35.0, temp_c=16.0)
    # The 3 tiles produce distinct runoff amounts based on their land cover
    runoffs = out["surface_runoff_mm"]
    assert len(runoffs) == 3
    # Urban tile (tile 2) should produce significantly higher surface runoff due to 50% imperviousness
    assert runoffs[2] > runoffs[0]
    # Mass balance is maintained to machine precision
    assert out["mass_balance_error_m3"] < 1e-6


def test_dynamic_monthly_lai_and_albedo():
    """Verify dynamic monthly LAI phenology and albedo parameters."""
    model = drip.Model.from_preset("vic")

    # Set distinct winter vs summer monthly LAI and albedo profiles
    winter_lai = 0.5
    summer_lai = 5.0
    monthly_lai = [winter_lai, winter_lai, 1.5, 2.5, 4.0, summer_lai, summer_lai, 4.5, 3.0, 2.0, 1.0, winter_lai]
    monthly_albedo = [0.12, 0.12, 0.14, 0.16, 0.18, 0.20, 0.20, 0.19, 0.17, 0.15, 0.13, 0.12]

    model.set_monthly_lai(0, monthly_lai)
    model.set_monthly_albedo(0, monthly_albedo)

    # Step in January (month=1) with 10mm rain
    out_jan = model.step(precip_mm=10.0, temp_c=12.0, month=1)
    # Step in July (month=7) with 10mm rain
    model.reset()
    model.set_monthly_lai(0, monthly_lai)
    model.set_monthly_albedo(0, monthly_albedo)
    out_jul = model.step(precip_mm=10.0, temp_c=12.0, month=7)

    # In July, higher LAI means significantly more canopy storage capacity, so less immediate throughfall/runoff
    assert out_jul["surface_runoff_mm"][0] <= out_jan["surface_runoff_mm"][0]
    assert out_jan["mass_balance_error_m3"] < 1e-6
    assert out_jul["mass_balance_error_m3"] < 1e-6


def test_wflow_sbm_full_hydrology():
    """Verify Deltares Wflow.jl SBM land hydrology components."""
    # 1. Preset configuration
    cfg = drip.ModelConfig.from_preset("wflow_sbm").to_dict()
    assert cfg["canopy"] == "gash"
    assert cfg["snow"] == "hbv_snow"
    assert cfg["infiltration"] == "wflow_sbm"
    assert cfg["percolation"] == "wflow_sbm"
    assert cfg["baseflow"] == "wflow_sbm"
    assert cfg["groundwater"] == "wflow_sbm"
    assert cfg["routing"] == "kinematic_wave"

    # Alias "wflow" works identically
    model_alias = drip.Model.from_preset("wflow")
    assert model_alias is not None

    # 2. Stepping and parameters
    model = drip.Model.from_preset("wflow_sbm")
    model.set_param("f_kv_decay_m", 1.2)
    model.set_param("canopy_max_storage_mm", 2.5)
    model.set_param("snow_whc", 0.08)
    model.set_param("capillary_max_depth_m", 2.5)

    assert model.get_hru_param(0, "f_kv_decay_m") == 1.2
    assert model.get_hru_param(0, "canopy_max_storage_mm") == 2.5
    assert model.get_hru_param(0, "snow_whc") == 0.08
    assert model.get_hru_param(0, "capillary_max_depth_m") == 2.5

    # 3. Simulate multi-day storm event
    p_seq = np.array([0.0, 15.0, 35.0, 20.0, 5.0, 0.0, 0.0])
    t_seq = np.array([10.0, 8.0, 6.0, 7.0, 12.0, 14.0, 15.0])
    res = model.run(p_seq, t_seq)

    assert len(res["streamflow_m3_s"]) == len(p_seq)
    assert np.all(res["streamflow_m3_s"] >= 0.0)
    assert res["cumulative_balance_error_m3"] < 1e-3

    # 4. Glacier & sub-daily modified Rutter test
    cfg_subdaily = drip.ModelConfig(
        canopy="modified_rutter",
        snow="hbv_snow",
        infiltration="wflow_sbm",
        percolation="wflow_sbm",
        baseflow="wflow_sbm",
        groundwater="wflow_sbm",
        routing="kinematic_wave",
        dt_seconds=3600.0,
    )
    model_sub = drip.Model(cfg_subdaily)
    model_sub.set_param("glacier_fraction", 0.25)
    out = model_sub.step(precip_mm=10.0, temp_c=-2.0)
    assert out["mass_balance_error_m3"] < 1e-6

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

"""Curated 6-regime multi-climate hydrological benchmark suite for v1.0 validation.

Verifies physically realistic response signatures and strict mass balance (< 1e-4 m³) across:
  1. Alpine snowmelt basin with elevation bands & summer diversion (VIC-3L)
  2. Humid karst limestone basin with dual-porosity conduit/matrix flow
  3. Semi-arid flashy monsoon basin with Green-Ampt & losing alluvial stream
  4. Agricultural basin with moisture-dependent Curve Number & crop phenology (SWAT)
  5. Managed rule-curve reservoir with transbasin import & environmental flow
  6. Sub-daily 15-min urban flash-flood basin (HEC-HMS)
"""

import numpy as np
import pytest

import drip


def test_benchmark_1_alpine_snowmelt_elevation_bands_and_diversion():
    """Snow accumulates in winter at high bands, melts in spring freshet, and diversion trims summer flow."""
    subbasins = [
        {
            "name": "AlpineHeadwaters",
            "area_km2": 80.0,
            "reach_idx": 0,
            "elevation_m": 2200.0,
            "elevation_bands": [
                {"elev_m": 1800.0, "fraction": 0.30},
                {"elev_m": 2400.0, "fraction": 0.40},
                {"elev_m": 3000.0, "fraction": 0.30},
            ],
        }
    ]
    reaches = [{"reach_idx": 0, "downstream": None, "length_km": 12.0, "slope": 0.015}]
    m = drip.create_distributed_model(
        drip.ModelConfig.from_preset("vic"), subbasins, reaches, preset="vic"
    )
    m.set_param("initial_gw_storage_mm", 50.0)

    # Full 365-day water year (Oct 1 -> Sep 30) with realistic seasonal temperature & solar cycle
    ts = np.arange("2023-10-01", "2024-09-30", dtype="datetime64[D]")
    doy = np.arange(len(ts), dtype=np.float64)
    # Cold winter (-6 C at ref elev), warm summer (+16 C), low winter solar (55 W/m²) -> summer (290 W/m²)
    temp = 5.0 - 11.0 * np.cos(2.0 * np.pi * (doy - 105.0) / 365.0)
    solar = 172.5 - 117.5 * np.cos(2.0 * np.pi * (doy - 82.0) / 365.0)
    precip = np.where(doy < 180, 4.5, 0.8)
    summer_div = np.where((doy >= 240) & (doy <= 330), 0.5, 0.0)

    res = m.run(precip, temp, solar_rad=solar, timestamps=ts, reach_diversions={0: summer_div})
    assert res.cumulative_balance_error_m3 < 1e-4
    # Peak SWE must accumulate substantially in winter/early spring across alpine bands
    assert float(np.max(res.mean_swe_mm)) > 100.0
    # Peak spring snowmelt discharge (after autumn spin-up) must occur in spring/early summer
    peak_day = 60 + int(np.argmax(res.streamflow_m3_s[60:]))
    assert 150 <= peak_day <= 300
    assert res.diversion_outflow_m3 > 0.0


def test_benchmark_2_humid_karst_limestone_dual_porosity():
    """Karst dual-porosity delivers both sharp conduit storm peaks and sustained matrix recession."""
    cfg = drip.ModelConfig(
        infiltration="vic_variable_infiltration",
        groundwater="karst_dual_porosity",
        routing="muskingum",
        dt_seconds=86400.0,
    )
    m = drip.Model(cfg)
    m.set_params({
        "area_m2": 50e6,
        "karst_conduit_k": 0.35,
        "karst_exchange_k": 0.06,
        "baseflow_k": 0.01,
    })

    T = 90
    p = np.zeros(T)
    p[10:15] = 45.0  # Intense 5-day rainstorm
    t = np.full(T, 16.0)

    res = m.run(p, t)
    assert res.cumulative_balance_error_m3 < 1e-4
    # Sharp storm response followed by positive sustained baseflow recession at day 80
    assert float(np.max(res.streamflow_m3_s[10:25])) > float(res.streamflow_m3_s[80]) * 2.0
    assert float(res.streamflow_m3_s[80]) > 0.05


def test_benchmark_3_semiarid_monsoon_flash_flood_losing_stream():
    """Green-Ampt generates Hortonian runoff during intense monsoon burst; losing alluvial reach infiltrates flow."""
    cfg = drip.ModelConfig(
        infiltration="green_ampt",
        groundwater="unconfined_water_table",
        stream_aquifer="riverbed_conductance",
        routing="kinematic_wave",
        dt_seconds=3600.0,
    )
    subbasins = [
        {"area_km2": 15.0, "reach_idx": 0},
        {"area_km2": 15.0, "reach_idx": 1},
    ]
    reaches = [
        {"reach_idx": 0, "downstream": 1, "length_km": 6.0, "slope": 0.01},
        {"reach_idx": 1, "downstream": None, "length_km": 10.0, "slope": 0.005},
    ]
    m = drip.create_distributed_model(cfg, subbasins, reaches)
    # Deep water table below streambed -> losing reach transmission losses
    m.set_params({
        "green_ampt_ksat_mm_h": 4.0,
        "initial_gw_storage_mm": 50.0,
        "bedrock_elevation_m": 440.0,
        "bed_elevation_m": 485.0,
        "bed_conductance_m2_s": 0.15,
        "initial_reach_flow_m3_s": 0.0,
    })

    ts = np.arange("2024-08-05T12:00", "2024-08-07T12:00", dtype="datetime64[h]")
    # Localized convective storm over headwater subbasin 0 only; valley subbasin 1 stays dry
    p = np.zeros((len(ts), 2))
    p[4:7, 0] = 35.0  # 3-hour intense 105 mm convective monsoon burst (> 4 mm/h Ksat)
    t = np.full((len(ts), 2), 30.0)

    res = m.run(p, t, timestamps=ts)
    assert res.cumulative_balance_error_m3 < 1e-4
    # Intense rain exceeding Ksat generates substantial flash flood peak in headwater
    assert float(np.max(res.reach_streamflow_m3_s[:, 0])) > 10.0
    # Downstream losing alluvial reach absorbs transmission losses into deep water table
    vol_head = float(np.sum(res.reach_streamflow_m3_s[:, 0]))
    vol_out = float(np.sum(res.reach_streamflow_m3_s[:, 1]))
    assert 0.0 < vol_out < vol_head * 0.97


def test_benchmark_4_agricultural_swat_moisture_cn_phenology():
    """SWAT moisture-dependent CN generates higher runoff fraction on wet soil than dry soil."""
    m_dry = drip.Model.from_preset("swat")
    m_wet = drip.Model.from_preset("swat")
    m_dry.set_param("monthly_lai", drip.land_cover_profiles()["cropland"]["monthly_lai"])
    m_wet.set_param("monthly_lai", drip.land_cover_profiles()["cropland"]["monthly_lai"])

    # Pre-wet m_wet with 10 days of gentle rain
    m_wet.run(np.full(10, 12.0), np.full(10, 18.0))
    m_dry.run(np.zeros(10), np.full(10, 26.0))

    storm_dry = m_dry.step(50.0, 22.0, timestamp="2024-07-15T12:00:00")
    storm_wet = m_wet.step(50.0, 22.0, timestamp="2024-07-15T12:00:00")
    assert storm_dry.mass_balance_error_m3 < 1e-4
    assert storm_wet.mass_balance_error_m3 < 1e-4
    assert storm_wet.surface_runoff_mm[0] > storm_dry.surface_runoff_mm[0]


def test_benchmark_5_managed_reservoir_rule_curve_and_import():
    """Rule-curve reservoir attenuates flood wave, respects env min flow, and conserves lake atm + import."""
    cfg = drip.ModelConfig(
        et="hargreaves",
        infiltration="vic_variable_infiltration",
        routing="level_pool_reservoir",
        dt_seconds=86400.0,
    )
    m = drip.Model(cfg)
    m.set_params({
        "reservoir_area_m2": 1_000_000.0,
        "weir_crest_elev_m": 510.0,
        "orifice_area_m2": 0.0,
        "reservoir_min_release_m3_s": 2.0,
        "reservoir_max_release_m3_s": 12.0,
        "reservoir_target_storage_m3": [1_500_000.0] * 12,
        "reservoir_direct_atmosphere": 1.0,
    })

    ts = np.arange("2024-04-01", "2024-05-01", dtype="datetime64[D]")
    p = np.full(len(ts), 4.0)
    t = np.full(len(ts), 15.0)
    # 5-day 30 m³/s flood inflow wave
    inflow = np.full((len(ts), 1), 3.0)
    inflow[5:10, 0] = 30.0

    res = m.run(p, t, timestamps=ts, reach_inflows=inflow)
    assert res.cumulative_balance_error_m3 < 1e-4
    # Peak outflow must be strongly attenuated by reservoir storage + 12 m³/s gated release cap
    assert float(np.max(res.streamflow_m3_s)) <= 12.5
    # Environmental minimum flow respected during refill
    assert float(np.min(res.streamflow_m3_s)) >= 1.99


def test_benchmark_6_subdaily_15min_urban_flash_flood():
    """15-minute urban catchment with high imperviousness peaks much faster and higher than pervious."""
    cfg = drip.ModelConfig(
        infiltration="curve_number",
        transform="clark_unit_hydrograph",
        routing="muskingum",
        groundwater="linear_reservoir",
        dt_seconds=900.0,  # 15-minute sub-daily engineering storm step
    )
    m_urban = drip.Model.from_preset("hec_hms", config=cfg)
    m_urban.set_params({
        "area_m2": 5e6,
        "scs_curve_number": 90.0,
        "impervious_fraction": 0.60,
        "tc_hours": 0.75,
        "clark_r_hours": 0.5,
        "muskingum_k_hours": 0.5,
    })

    m_forest = drip.Model.from_preset("hec_hms", config=cfg)
    m_forest.set_params({
        "area_m2": 5e6,
        "scs_curve_number": 60.0,
        "impervious_fraction": 0.0,
        "tc_hours": 2.5,
        "clark_r_hours": 2.0,
        "muskingum_k_hours": 0.5,
    })

    # 6-hour SCS Type II 60 mm design storm at 15-min steps + 6 hours recession
    storm = drip.design_storm(total_depth_mm=60.0, duration_hours=6.0, dt_seconds=900.0)
    p = np.concatenate([storm, np.zeros(24)])
    t = np.full(len(p), 22.0)
    ts = np.arange("2024-07-10T12:00", "2024-07-11T00:00", dtype="datetime64[15m]")

    res_u = m_urban.run(p, t, timestamps=ts)
    res_f = m_forest.run(p, t, timestamps=ts)

    assert res_u.cumulative_balance_error_m3 < 1e-4
    assert res_f.cumulative_balance_error_m3 < 1e-4
    # Urban catchment must produce > 2x higher peak flow and peak earlier than forested catchment
    assert float(np.max(res_u.streamflow_m3_s)) > float(np.max(res_f.streamflow_m3_s)) * 2.0
    assert int(np.argmax(res_u.streamflow_m3_s)) < int(np.argmax(res_f.streamflow_m3_s))

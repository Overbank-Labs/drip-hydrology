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

"""Tests for v1.0 Phase 3 operational hydrology: sub-daily timestamps/diurnal physics,
time-varying water management (boundary inflows, scheduled diversions, rule-curve reservoirs),
and multi-gauge spatial zone/multiplier calibration.
"""

import numpy as np
import pytest

import drip


def test_subdaily_timestamps_drive_diurnal_et_cycle_and_conserve_mass():
    """Hourly datetime64 timestamps must yield zero nighttime Hargreaves PET, noon peak, and exact 24h integral."""
    cfg_hr = drip.ModelConfig(et="hargreaves", dt_seconds=3600.0)
    m_hr = drip.Model(cfg_hr)

    # 24 hourly timestamps on summer solstice (June 21, UTC)
    ts_hr = np.arange("2024-06-21T00:00", "2024-06-22T00:00", dtype="datetime64[h]")
    p_hr = np.zeros(24, dtype=np.float64)
    t_hr = np.full(24, 22.0, dtype=np.float64)
    tmin_hr = np.full(24, 14.0, dtype=np.float64)
    tmax_hr = np.full(24, 30.0, dtype=np.float64)

    et_by_hour = []
    for i in range(24):
        out = m_hr.step(
            p_hr[i], t_hr[i], temp_min=tmin_hr[i], temp_max=tmax_hr[i], timestamp=ts_hr[i]
        )
        assert out.mass_balance_error_m3 < 1e-4
        et_by_hour.append(out.et_mm[0])

    # Midnight (hour 0, 1, 2, 23) has zero solar radiation -> zero Hargreaves ET
    assert et_by_hour[0] == pytest.approx(0.0, abs=1e-12)
    assert et_by_hour[1] == pytest.approx(0.0, abs=1e-12)
    assert et_by_hour[23] == pytest.approx(0.0, abs=1e-12)
    # Solar noon (hour 12) must be the peak daytime ET
    assert int(np.argmax(et_by_hour)) == 12
    assert et_by_hour[12] > 0.1

    # Compare batch run() with timestamps against daily total
    m_hr2 = drip.Model(cfg_hr)
    res_hr = m_hr2.run(p_hr, t_hr, temp_min=tmin_hr, temp_max=tmax_hr, timestamps=ts_hr)
    assert res_hr.cumulative_balance_error_m3 < 1e-4

    # Compare 24h wet-soil ET sum to 1-day step ET (within ~5% due to soil moisture drawdown)
    m_day = drip.Model(drip.ModelConfig(et="hargreaves", dt_seconds=86400.0))
    res_day = m_day.step(0.0, 22.0, temp_min=14.0, temp_max=30.0, timestamp="2024-06-21T12:00:00")
    assert sum(et_by_hour) == pytest.approx(res_day.et_mm[0], rel=0.05)


def test_boundary_inflows_and_scheduled_diversions_conserve_mass():
    """Reach boundary inflows (e.g. transbasin imports) and scheduled canal diversions conserve domain mass."""
    subbasins = [
        {"area_km2": 10.0, "reach_idx": 0},
        {"area_km2": 10.0, "reach_idx": 1},
    ]
    reaches = [
        {"reach_idx": 0, "downstream": 1, "length_km": 5.0},
        {"reach_idx": 1, "downstream": None, "length_km": 5.0},
    ]
    m = drip.create_distributed_model(
        drip.ModelConfig.from_preset("vic"), subbasins, reaches, preset="vic"
    )
    m.set_param("initial_reach_flow_m3_s", 0.0)

    T = 15
    p = np.zeros(T, dtype=np.float64)
    t = np.full(T, 15.0, dtype=np.float64)

    # Inject 10 m³/s transbasin tunnel transfer into reach 0 for days 3..9, divert 3 m³/s at reach 1
    inflow_series = np.zeros(T, dtype=np.float64)
    inflow_series[3:9] = 10.0
    div_series = np.zeros(T, dtype=np.float64)
    div_series[3:12] = 3.0

    base_res = m.run(p, t)
    m.reset()
    managed_res = m.run(
        p,
        t,
        reach_inflows={0: inflow_series},
        reach_diversions={1: div_series},
    )

    assert managed_res.cumulative_balance_error_m3 < 1e-4
    # Exact external inflow volume = 6 days * 10 m³/s * 86400 s = 5,184,000 m³
    assert managed_res.external_inflow_m3 == pytest.approx(6.0 * 10.0 * 86400.0, rel=1e-9)
    assert managed_res.diversion_outflow_m3 > 0.0
    # Outlet flow with 10 m³/s import minus 3 m³/s diversion must exceed natural dry flow significantly
    assert managed_res.streamflow_m3_s[6] > base_res.streamflow_m3_s[6] + 4.0


def test_rule_curve_reservoir_prescribed_release_and_lake_atmosphere():
    """LevelPoolReservoir supports seasonal target-storage guide curves, min/max releases,
    prescribed release schedules, and direct lake surface precip/evap with strict conservation.
    """
    cfg = drip.ModelConfig(
        et="hargreaves",
        routing="level_pool_reservoir",
        groundwater="linear_reservoir",
        dt_seconds=86400.0,
    )
    m = drip.Model(cfg)
    m.set_param("baseflow_k", 0.0)
    m.set_param("reservoir_area_m2", 500_000.0)
    m.set_param("weir_crest_elev_m", 520.0)  # High spillway so guide curve governs
    m.set_param("orifice_area_m2", 0.0)
    m.set_param("reservoir_min_release_m3_s", 1.5)
    m.set_param("reservoir_max_release_m3_s", 8.0)
    # Drawdown target in winter (Jan–Mar = 200k m³), refill in spring/summer (Apr–Dec = 800k m³)
    guide_curve = [200_000.0] * 3 + [800_000.0] * 9
    m.set_param("reservoir_target_storage_m3", guide_curve)
    m.set_param("reservoir_direct_atmosphere", 1.0)

    # 10 days in January (target 200k m³) with 5 m³/s inflow, then 10 days in June (target 800k m³)
    ts = np.concatenate([
        np.arange("2024-01-01", "2024-01-11", dtype="datetime64[D]"),
        np.arange("2024-06-01", "2024-06-11", dtype="datetime64[D]"),
    ])
    p = np.full(20, 5.0, dtype=np.float64)
    t = np.full(20, 18.0, dtype=np.float64)
    inflows = np.full((20, 1), 5.0, dtype=np.float64)

    res_rule = m.run(p, t, timestamps=ts, reach_inflows=inflows)
    assert res_rule.cumulative_balance_error_m3 < 1e-4
    # In June when target storage rises to 800k m³, reservoir stores inflow and releases only min_release=1.5 m³/s
    assert res_rule.streamflow_m3_s[10] == pytest.approx(1.5, abs=0.05)

    # Now test prescribed release override on days 12..15 = 4.25 m³/s (NaN elsewhere -> rule curve)
    prescribed = np.full(20, np.nan, dtype=np.float64)
    prescribed[12:16] = 4.25
    m.reset()
    res_presc = m.run(
        p, t, timestamps=ts, reach_inflows=inflows, reservoir_releases={0: prescribed}
    )
    assert res_presc.cumulative_balance_error_m3 < 1e-4
    for day in range(12, 16):
        assert res_presc.streamflow_m3_s[day] == pytest.approx(4.25, abs=1e-6)


def test_multi_gauge_and_spatial_zone_scale_calibration():
    """Verify multi-gauge weighted DDS calibration with @zone masks and __scale multipliers."""
    ny, nx = 4, 4
    # Top 2 rows drain to reach 0 (headwater), bottom 2 rows drain to reach 1 (outlet)
    cell_to_reach = np.zeros((ny, nx), dtype=np.int32)
    cell_to_reach[2:, :] = 1
    north_mask = np.zeros((ny, nx), dtype=bool)
    north_mask[:2, :] = True
    south_mask = ~north_mask

    base_model = drip.create_grid_model(
        shape=(ny, nx),
        dx_m=1000.0,
        dy_m=1000.0,
        preset="vic",
        cell_to_reach=cell_to_reach,
        downstream_reaches=[1, None],
    )
    # Give baseline heterogeneous arno_d1 across the grid
    base_d1 = np.linspace(8.0, 16.0, ny * nx).reshape(ny, nx)
    base_model.set_param("arno_d1", base_d1)

    T = 40
    rng = np.random.default_rng(123)
    p = rng.uniform(0.0, 25.0, size=(T, ny, nx))
    t = np.full((T, ny, nx), 14.0)

    # Synthetic truth: north vic_b=0.45, south vic_b=0.10, arno_d1 scaled by 1.5x
    truth = base_model.clone()
    truth_b = np.where(north_mask, 0.45, 0.10)
    truth.set_param("vic_b_infilt", truth_b)
    truth.set_param("arno_d1", base_d1 * 1.5)
    truth_out = truth.run(p, t, return_grids=False)
    obs_gauges = {
        0: (truth_out.reach_streamflow_m3_s[:, 0], 0.5),
        1: (truth_out.reach_streamflow_m3_s[:, 1], 0.5),
    }

    best_params, info = drip.calibrate(
        base_model,
        p,
        t,
        observed_flow=obs_gauges,
        zone_masks={"north": north_mask, "south": south_mask},
        parameter_bounds={
            "vic_b_infilt@north": (0.05, 0.65),
            "vic_b_infilt@south": (0.05, 0.65),
            "arno_d1__scale": (0.5, 2.5),
        },
        max_evals=30,
        workers=2,
        seed=42,
    )
    assert "vic_b_infilt@north" in best_params
    assert "arno_d1__scale" in best_params
    assert 0 in info["gauge_metrics"] and 1 in info["gauge_metrics"]
    assert info["final_score"] > 0.85
    # Verify relative spatial pattern of arno_d1 was preserved by __scale
    d1_0 = base_model.get_hru_param(0, "arno_d1")
    d1_last = base_model.get_hru_param(15, "arno_d1")
    assert (d1_last / d1_0) == pytest.approx(16.0 / 8.0, rel=1e-6)

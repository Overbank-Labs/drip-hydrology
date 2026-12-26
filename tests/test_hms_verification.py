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

"""Formal verification tests benchmarking drip against canonical HEC-HMS model equations."""

import numpy as np
import pytest
import drip


def test_verify_scs_curve_number_against_hec_hms():
    """Verify SCS Curve Number runoff calculation matches HEC-HMS equation identically."""
    cns = [60.0, 75.0, 85.0, 95.0]
    precips = [0.0, 5.0, 15.0, 25.0, 40.0, 60.0, 80.0, 120.0]

    for cn in cns:
        s_mm = (25400.0 / cn) - 254.0
        ia_mm = 0.2 * s_mm

        # HEC-HMS exact formula (Chapter 4, Technical Reference Manual)
        expected_q = [
            ((p - ia_mm) ** 2 / (p - ia_mm + s_mm)) if p > ia_mm else 0.0
            for p in precips
        ]

        cfg = drip.ModelConfig(
            canopy="bucket",
            infiltration="curve_number",
            transform="passthrough",
            dt_seconds=3600.0,
        )
        for p, q_hms in zip(precips, expected_q):
            model = drip.Model(cfg)
            model.set_param("canopy_max_storage_mm", 0.0)
            model.set_param("scs_curve_number", cn)
            out = model.step(precip_mm=p, temp_c=18.0)
            q_drip = out["surface_runoff_mm"][0]

            assert np.isclose(q_drip, q_hms, atol=1e-10), (
                f"Mismatch for CN={cn}, P={p}: drip={q_drip}, hms={q_hms}"
            )


def test_verify_initial_constant_against_hec_hms():
    """Verify Initial and Constant loss rate matches HEC-HMS formulation."""
    init_loss_mm = 12.0
    const_rate_mm_h = 3.5
    dt_seconds = 3600.0
    precip_series = [4.0, 5.0, 6.0, 10.0, 8.0, 2.0, 0.0]

    # Theoretical HEC-HMS manual stepping
    expected_runoff = []
    satisfied_init = 0.0
    for p in precip_series:
        deficit = max(0.0, init_loss_mm - satisfied_init)
        absorbed = min(p, deficit)
        satisfied_init += absorbed
        rem = p - absorbed
        max_const = const_rate_mm_h * (dt_seconds / 3600.0)
        q = max(0.0, rem - max_const)
        expected_runoff.append(q)

    cfg = drip.ModelConfig(
        canopy="bucket",
        infiltration="initial_constant",
        transform="passthrough",
        dt_seconds=dt_seconds,
    )
    model = drip.Model(cfg)
    model.set_param("canopy_max_storage_mm", 0.0)
    model.set_param("initial_loss_mm", init_loss_mm)
    model.set_param("constant_loss_rate_mm_h", const_rate_mm_h)

    drip_runoff = []
    for p in precip_series:
        out = model.step(precip_mm=p, temp_c=18.0)
        drip_runoff.append(out["surface_runoff_mm"][0])

    assert np.allclose(drip_runoff, expected_runoff, atol=1e-10)


def test_verify_muskingum_routing_against_hec_hms():
    """Verify Muskingum reach routing matches USACE EM 1110-2-1417 benchmark."""
    k_hours = 12.0
    x = 0.2
    dt_seconds = 3600.0
    dt_hours = dt_seconds / 3600.0

    # HEC-HMS Muskingum routing coefficients
    denom = 2.0 * k_hours * (1.0 - x) + dt_hours
    c1 = (dt_hours - 2.0 * k_hours * x) / denom
    c2 = (dt_hours + 2.0 * k_hours * x) / denom
    c3 = (2.0 * k_hours * (1.0 - x) - dt_hours) / denom

    # Flood hydrograph preceded by steady-state flow to match reach initial conditions
    flood = np.array([20.0, 45.0, 90.0, 120.0, 95.0, 70.0, 45.0, 30.0, 20.0, 15.0, 10.0])
    inflows = np.concatenate([np.full(60, 10.0), flood])

    # Setup single-reach drip model
    cfg = drip.ModelConfig(
        groundwater="passive",
        stream_aquifer="one_way_gaining",
        routing="muskingum",
        dt_seconds=dt_seconds,
    )
    subbasins = [{"name": "Sub", "area_m2": 1.0, "reach_idx": 0}]
    reaches = [{"reach_idx": 0, "downstream": None, "routing": "muskingum"}]
    model = drip.create_distributed_model(
        config=cfg,
        subbasins=subbasins,
        reaches=reaches,
        params={
            "muskingum_k_hours_0": k_hours,
            "muskingum_x_0": x,
            "baseflow_k": 0.0,
            "initial_gw_storage_mm": 0.0,
            "canopy_max_storage_mm": 0.0,
            "impervious_fraction": 1.0,
        },
    )

    precip_equivalent_mm = (inflows * dt_seconds * 1e3) / 1.0
    temp = np.full_like(inflows, 18.0)

    res = model.run(precip_equivalent_mm, temp)
    drip_outflows = res["streamflow_m3_s"]

    # Calculate exact theoretical HEC-HMS outflows using previous step recursion
    hms_outflows = np.zeros_like(inflows)
    hms_outflows[:60] = drip_outflows[:60]
    for t in range(60, len(inflows)):
        hms_outflows[t] = c1 * inflows[t] + c2 * inflows[t - 1] + c3 * hms_outflows[t - 1]

    # Verify peak arrival time and hydrograph shape match HEC-HMS to machine precision
    assert np.argmax(drip_outflows[60:]) == np.argmax(hms_outflows[60:])
    corr = np.corrcoef(drip_outflows[60:], hms_outflows[60:])[0, 1]
    assert np.isclose(corr, 1.0, atol=1e-6)
    assert np.max(np.abs(drip_outflows[60:] - hms_outflows[60:])) < 1e-6


def test_verify_clark_unit_hydrograph_against_hec_hms():
    """Verify Clark Unit Hydrograph translation and linear reservoir attenuation."""
    tc_hours = 3.0
    r_hours = 2.0
    dt_seconds = 3600.0

    # 1. HEC-HMS dimensionless time-area translation
    tc_sec = tc_hours * 3600.0
    n_steps = int(np.ceil(tc_sec / dt_seconds))
    cum_a = [0.0]
    for k in range(1, n_steps + 1):
        t_frac = min(1.0, (k * dt_seconds) / tc_sec)
        a = 1.414 * (t_frac ** 1.5) if t_frac <= 0.5 else 1.0 - 1.414 * ((1.0 - t_frac) ** 1.5)
        cum_a.append(a)
    delta_a = np.diff(cum_a)

    excess_input_mm = 50.0
    translated = delta_a * excess_input_mm

    # 2. Linear reservoir routing
    r_sec = r_hours * 3600.0
    c_a = dt_seconds / (r_sec + 0.5 * dt_seconds)

    expected_q = []
    storage = 0.0
    for t in range(len(translated) + 10):
        inflow = translated[t] if t < len(translated) else 0.0
        avail = storage + inflow
        outflow = c_a * avail
        storage = avail - outflow
        expected_q.append(outflow)

    # 3. Drip simulation with Clark UH (with direct reach pass-through)
    cfg = drip.ModelConfig(
        canopy="bucket",
        infiltration="curve_number",
        transform="clark_unit_hydrograph",
        baseflow="linear_reservoir",
        groundwater="passive",
        routing="lumped_lag",
        dt_seconds=dt_seconds,
    )
    subbasins = [{"name": "Sub", "area_km2": 1.0, "reach_idx": 0}]
    reaches = [{"reach_idx": 0, "downstream": None, "lag_steps": 0, "routing": "lumped_lag"}]
    model = drip.create_distributed_model(
        config=cfg,
        subbasins=subbasins,
        reaches=reaches,
        params={
            "canopy_max_storage_mm": 0.0,
            "linear_interflow_k": 0.0,
            "baseflow_k": 0.0,
            "initial_gw_storage_mm": 0.0,
            "impervious_fraction": 1.0,
            "tc_hours": tc_hours,
            "clark_r_hours": r_hours,
            "lag_steps": 0,
        },
    )

    p_series = np.zeros(len(expected_q))
    p_series[0] = excess_input_mm
    t_series = np.full_like(p_series, 18.0)

    res = model.run(p_series, t_series)
    # Area = 1 km² = 1e6 m², flow m³/s = (mm * 1e-3 * 1e6) / 3600 = mm * (1000 / 3600)
    drip_flow_mm = res["streamflow_m3_s"] * 3600.0 / 1e3

    assert np.allclose(drip_flow_mm, expected_q, atol=1e-12)
    # Mass conservation: output plus remaining storage equals input
    assert res["cumulative_balance_error_m3"] < 1e-4


def test_verify_scs_unit_hydrograph_against_hec_hms():
    """Verify SCS Unit Hydrograph transform matches standard HEC-HMS 484 dimensionless UH."""
    t_tab = np.array([
        0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5,
        1.6, 1.7, 1.8, 1.9, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0, 4.5, 5.0,
    ])
    q_tab = np.array([
        0.0, 0.03, 0.10, 0.19, 0.31, 0.47, 0.66, 0.82, 0.93, 0.99, 1.00, 0.99, 0.93, 0.86,
        0.78, 0.68, 0.56, 0.46, 0.39, 0.33, 0.28, 0.207, 0.147, 0.107, 0.077, 0.055, 0.040,
        0.029, 0.021, 0.015, 0.011, 0.005, 0.0,
    ])

    dt_seconds = 3600.0
    lag_hours = 2.5
    tp_sec = 0.5 * dt_seconds + lag_hours * 3600.0
    n_steps = int(np.ceil((5.0 * tp_sec) / dt_seconds))

    raw_w = [
        np.interp((k + 0.5) * dt_seconds / tp_sec, t_tab, q_tab, left=0.0, right=0.0)
        for k in range(n_steps)
    ]
    weights = np.array(raw_w) / np.sum(raw_w)

    excess_mm = 40.0
    expected_hms = weights * excess_mm

    cfg = drip.ModelConfig(
        canopy="bucket",
        infiltration="curve_number",
        transform="scs_unit_hydrograph",
        baseflow="linear_reservoir",
        groundwater="passive",
        routing="lumped_lag",
        dt_seconds=dt_seconds,
    )
    subbasins = [{"name": "Sub", "area_km2": 1.0, "reach_idx": 0}]
    reaches = [{"reach_idx": 0, "downstream": None, "lag_steps": 0, "routing": "lumped_lag"}]
    model = drip.create_distributed_model(
        config=cfg,
        subbasins=subbasins,
        reaches=reaches,
        params={
            "canopy_max_storage_mm": 0.0,
            "linear_interflow_k": 0.0,
            "baseflow_k": 0.0,
            "initial_gw_storage_mm": 0.0,
            "impervious_fraction": 1.0,
            "uh_lag_hours": lag_hours,
            "lag_steps": 0,
        },
    )

    p_series = np.zeros(len(expected_hms))
    p_series[0] = excess_mm
    t_series = np.full_like(p_series, 18.0)

    res = model.run(p_series, t_series)
    drip_flow_mm = res["streamflow_m3_s"] * 3600.0 / 1e3

    assert np.allclose(drip_flow_mm, expected_hms, atol=1e-12)


def test_verify_end_to_end_watershed_hec_hms():
    """Verify complete end-to-end HEC-HMS model simulation: Design storm + SCS CN + SCS UH + Muskingum."""
    dt_seconds = 3600.0
    area_km2 = 50.0
    area_m2 = area_km2 * 1e6
    cn = 80.0
    lag_hours = 3.0
    k_hours = 6.0
    x = 0.2

    # 1. Generate 24-hr design storm hyetograph
    precip_mm = drip.design_storm(total_depth_mm=75.0, duration_hours=24.0, dt_seconds=dt_seconds)

    # 2. Theoretical HEC-HMS calculation step-by-step
    # A. SCS Loss
    s_mm = (25400.0 / cn) - 254.0
    ia_mm = 0.2 * s_mm
    cum_p = np.cumsum(precip_mm)
    cum_pe = np.where(cum_p > ia_mm, ((cum_p - ia_mm) ** 2) / (cum_p - ia_mm + s_mm), 0.0)
    inc_pe = np.diff(np.insert(cum_pe, 0, 0.0))

    # B. SCS UH convolution
    t_tab = np.array([
        0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5,
        1.6, 1.7, 1.8, 1.9, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0, 4.5, 5.0,
    ])
    q_tab = np.array([
        0.0, 0.03, 0.10, 0.19, 0.31, 0.47, 0.66, 0.82, 0.93, 0.99, 1.00, 0.99, 0.93, 0.86,
        0.78, 0.68, 0.56, 0.46, 0.39, 0.33, 0.28, 0.207, 0.147, 0.107, 0.077, 0.055, 0.040,
        0.029, 0.021, 0.015, 0.011, 0.005, 0.0,
    ])
    tp_sec = 0.5 * dt_seconds + lag_hours * 3600.0
    n_uh = int(np.ceil((5.0 * tp_sec) / dt_seconds))
    raw_w = [
        np.interp((k + 0.5) * dt_seconds / tp_sec, t_tab, q_tab, left=0.0, right=0.0)
        for k in range(n_uh)
    ]
    uh_weights = np.array(raw_w) / np.sum(raw_w)

    direct_runoff_mm = np.convolve(inc_pe, uh_weights)[:len(precip_mm)]
    inflow_m3_s = (direct_runoff_mm * 1e-3 * area_m2) / dt_seconds

    # C. Muskingum routing
    denom = 2.0 * k_hours * 3600.0 * (1.0 - x) + dt_seconds
    c1 = (dt_seconds - 2.0 * k_hours * 3600.0 * x) / denom
    c2 = (dt_seconds + 2.0 * k_hours * 3600.0 * x) / denom
    c3 = (2.0 * k_hours * 3600.0 * (1.0 - x) - dt_seconds) / denom

    hms_outlet_flow = np.zeros_like(inflow_m3_s)
    hms_outlet_flow[0] = c1 * inflow_m3_s[0]
    for t in range(1, len(inflow_m3_s)):
        hms_outlet_flow[t] = c1 * inflow_m3_s[t] + c2 * inflow_m3_s[t - 1] + c3 * hms_outlet_flow[t - 1]
    hms_outlet_flow = np.maximum(0.0, hms_outlet_flow)

    # 3. Drip simulation
    cfg = drip.ModelConfig(
        canopy="bucket",
        infiltration="curve_number",
        transform="scs_unit_hydrograph",
        baseflow="linear_reservoir",
        groundwater="linear_reservoir",
        routing="muskingum",
        dt_seconds=dt_seconds,
    )
    subbasins = [{"name": "Basin", "area_km2": area_km2, "reach_idx": 0}]
    reaches = [{"reach_idx": 0, "downstream": None, "routing": "muskingum"}]
    model = drip.create_distributed_model(
        config=cfg,
        subbasins=subbasins,
        reaches=reaches,
        params={
            "scs_curve_number_0": cn,
            "uh_lag_hours_0": lag_hours,
            "muskingum_k_hours_0": k_hours,
            "muskingum_x_0": x,
            "canopy_max_storage_mm": 0.0,
            "linear_interflow_k": 0.0,
            "baseflow_k": 0.0,
            "initial_gw_storage_mm": 0.0,
            "initial_reach_flow_m3_s_0": 0.0,
            "initial_reach_storage_m3_0": 0.0,
        },
    )

    temp_series = np.full_like(precip_mm, 18.0)
    res = model.run(precip_mm, temp_series)
    drip_outlet_flow = res["streamflow_m3_s"]

    # End-to-end correlation and Nash-Sutcliffe Efficiency (NSE)
    corr = np.corrcoef(drip_outlet_flow, hms_outlet_flow)[0, 1]
    denom_nse = np.sum((hms_outlet_flow - np.mean(hms_outlet_flow)) ** 2)
    nse = 1.0 - (np.sum((hms_outlet_flow - drip_outlet_flow) ** 2) / (denom_nse + 1e-12))

    assert corr > 0.999
    assert nse > 0.999
    assert res["cumulative_balance_error_m3"] < 1e-3

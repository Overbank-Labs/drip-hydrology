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

"""Analytical and textbook physics verification suite for drip.

Verifies every core hydrological process module against closed-form analytical solutions
and published reference standards (FAO-56, Mein-Larson Green-Ampt, Liang et al. VIC,
Neitsch et al. SWAT, Schaake Noah-MP, Bergstrom HBV, Beven & Kirkby TOPMODEL,
Mualem-van Genuchten, Brooks-Corey, Dupuit-Forchheimer Darcy, Cunge Muskingum-Cunge,
Manning Kinematic Wave, Level-Pool Weir/Orifice Hydraulics, and Gash Canopy Interception).
"""

import json
import math
import numpy as np
import pytest

import drip


def _fao56_ra(lat_rad: float, doy: float) -> float:
    """FAO-56 Eq. 21 extraterrestrial radiation Ra [MJ / (m² · day)]."""
    delta = 0.409 * math.sin(2.0 * math.pi / 365.0 * doy - 1.39)
    ws = math.acos(max(-1.0, min(1.0, -math.tan(lat_rad) * math.tan(delta))))
    dr = 1.0 + 0.033 * math.cos(2.0 * math.pi / 365.0 * doy)
    gsc = 0.0820
    return max(
        0.0,
        (24.0 * 60.0 / math.pi)
        * gsc
        * dr
        * (ws * math.sin(lat_rad) * math.sin(delta) + math.cos(lat_rad) * math.cos(delta) * math.sin(ws)),
    )


def _fao56_penman_monteith(
    t_min: float,
    t_max: float,
    rs_w_m2: float,
    ea_kpa: float,
    u2_m_s: float,
    lat_rad: float,
    elev_m: float,
    doy: float,
    albedo: float = 0.23,
) -> float:
    """Exact FAO-56 Paper 56 daily reference ET0 (Eq. 6, 7-8, 12-13, 21, 38-40)."""
    t_mean = 0.5 * (t_min + t_max)
    e0 = lambda tc: 0.6108 * math.exp(17.27 * tc / (tc + 237.3))
    es = 0.5 * (e0(t_max) + e0(t_min))
    es_tmean = e0(t_mean)
    vpd = max(0.0, es - min(ea_kpa, es))
    delta = 4098.0 * es_tmean / ((t_mean + 237.3) ** 2)
    p_atm = 101.3 * (((293.0 - 0.0065 * elev_m) / 293.0) ** 5.26)
    gamma = 0.000665 * p_atm

    rs_mj = rs_w_m2 * 86400.0 * 1e-6
    rns = (1.0 - albedo) * rs_mj
    ra = _fao56_ra(lat_rad, doy)
    rso = (0.75 + 2.0e-5 * elev_m) * ra
    rs_rso = max(0.3, min(1.0, rs_mj / rso)) if rso > 1.0 else 0.5
    sigma = 4.903e-9
    rnl = (
        sigma
        * 0.5
        * ((t_max + 273.15) ** 4 + (t_min + 273.15) ** 4)
        * max(0.02, 0.34 - 0.14 * math.sqrt(max(0.05, ea_kpa)))
        * (1.35 * rs_rso - 0.35)
    )
    rn = max(0.0, rns - max(0.0, rnl))
    num = 0.408 * delta * rn + gamma * (900.0 / (t_mean + 273.15)) * u2_m_s * vpd
    den = delta + gamma * (1.0 + 0.34 * u2_m_s)
    return max(0.0, num / den)


def test_verify_penman_monteith_fao56():
    """Verify Penman-Monteith matches FAO-56 Paper 56 Examples 17 (Uccle) & 18 (Cabinda)."""
    # Example 17: Uccle/Brussels (50.8°N, z=100 m, 6 July / DOY 187), FAO-56 published ET0 = 3.9 mm/d
    # Example 18: Cabinda, Angola (-5.55°S, z=20 m, 15 April / DOY 105), FAO-56 published ET0 ≈ 5.6 mm/d
    cases = [
        (50.8, 100.0, "2023-07-06", 187.0, 12.3, 21.5, 22.07e6 / 86400.0, 1.409, 2.078, 3.85, 4.00),
        (-5.55, 20.0, "2023-04-15", 105.0, 25.6, 34.8, 22.07e6 / 86400.0, 2.850, 2.000, 5.45, 5.75),
    ]
    for lat_deg, elev_m, date_str, doy, tmin, tmax, rs_w, ea, u2, lo_pub, hi_pub in cases:
        lat_rad = math.radians(lat_deg)
        expected_et0 = _fao56_penman_monteith(tmin, tmax, rs_w, ea, u2, lat_rad, elev_m, doy, albedo=0.23)
        assert lo_pub <= expected_et0 <= hi_pub

        cfg = drip.ModelConfig(et="penman_monteith", dt_seconds=86400.0)
        m = drip.Model(cfg)
        m.set_params({
            "latitude_rad": lat_rad,
            "elevation_m": elev_m,
            "monthly_albedo": [0.23] * 12,
            "canopy_max_storage_mm": 0.0,
        })
        # Fully wet soil so unstressed AET == PET exactly
        st = json.loads(m.state_json())
        st["hrus_state"][0]["soil_moisture_fraction"] = [0.38, 0.38, 0.38]
        m.set_state_json(json.dumps(st))

        out = m.step(
            precip_mm=0.0,
            temp_c=0.5 * (tmin + tmax),
            temp_min=tmin,
            temp_max=tmax,
            solar_rad=rs_w,
            vapor_press=ea,
            wind_speed=u2,
            timestamp=date_str,
        )
        assert np.isclose(out.et_mm[0], expected_et0, rtol=1e-10, atol=1e-10)
        assert out.mass_balance_error_m3 < 1e-6


def test_verify_hargreaves_and_diurnal_integral():
    """Verify Hargreaves-Samani FAO-56 Eq. 52 & sub-daily half-cosine diurnal solar conservation."""
    for lat_deg, date_str, doy in [(45.0, "2023-07-15", 196.0), (45.0, "2023-01-15", 15.0), (-33.9, "2023-01-15", 15.0)]:
        lat_rad = math.radians(lat_deg)
        tmin, tmax = 12.0, 28.0
        tmean = 20.0
        ra = _fao56_ra(lat_rad, doy)
        expected = 0.0023 * 0.408 * ra * (tmean + 17.8) * math.sqrt(tmax - tmin)

        m = drip.Model(drip.ModelConfig(et="hargreaves", dt_seconds=86400.0))
        m.set_params({"latitude_rad": lat_rad, "canopy_max_storage_mm": 0.0})
        st = json.loads(m.state_json())
        st["hrus_state"][0]["soil_moisture_fraction"] = [0.38, 0.38, 0.38]
        m.set_state_json(json.dumps(st))

        out = m.step(0.0, tmean, temp_min=tmin, temp_max=tmax, timestamp=date_str)
        assert np.isclose(out.et_mm[0], expected, atol=1e-10)

    # Sub-daily 24-hour integral of hourly Hargreaves PET must equal daily PET (within < 0.5%)
    # and produce strictly zero ET at midnight
    lat_rad = math.radians(40.0)
    doy = 172.0  # Summer solstice
    ra = _fao56_ra(lat_rad, doy)
    expected_daily = 0.0023 * 0.408 * ra * (20.0 + 17.8) * math.sqrt(12.0)

    m_hr = drip.Model(drip.ModelConfig(et="hargreaves", dt_seconds=3600.0))
    m_hr.set_params({"latitude_rad": lat_rad, "canopy_max_storage_mm": 20.0})
    st = json.loads(m_hr.state_json())
    # Wet canopy guarantees unstressed AET == PET across all 24 hours without soil drydown
    st["hrus_state"][0]["canopy_storage_mm"] = 20.0
    m_hr.set_state_json(json.dumps(st))

    ts = np.arange("2023-06-21T00:00", "2023-06-22T00:00", dtype="datetime64[h]")
    hourly_et = np.array([
        m_hr.step(0.0, 20.0, temp_min=14.0, temp_max=26.0, timestamp=str(t_i)).et_mm[0]
        for t_i in ts
    ])
    assert hourly_et[0] == 0.0
    assert hourly_et[12] == float(np.max(hourly_et))
    assert np.isclose(np.sum(hourly_et), expected_daily, rtol=5e-3)


def test_verify_priestley_taylor_analytical():
    """Verify Priestley-Taylor (1972) PET matches alpha * delta/(delta+gamma) * Rn/lambda."""
    lat_rad = math.radians(40.0)
    elev_m = 500.0
    doy = 196.0
    t, tmin, tmax = 22.0, 16.0, 28.0
    rs_w = 280.0
    ea = 1.6
    albedo = 0.20

    delta = 4098.0 * (0.6108 * math.exp(17.27 * t / (t + 237.3))) / ((t + 237.3) ** 2)
    p_atm = 101.3 * (((293.0 - 0.0065 * elev_m) / 293.0) ** 5.26)
    gamma = 0.000665 * p_atm
    rs_mj = rs_w * 86400.0 * 1e-6
    rns = (1.0 - albedo) * rs_mj
    rso = (0.75 + 2.0e-5 * elev_m) * _fao56_ra(lat_rad, doy)
    rs_rso = max(0.3, min(1.0, rs_mj / rso))
    rnl = 4.903e-9 * 0.5 * ((tmax + 273.15) ** 4 + (tmin + 273.15) ** 4) * (0.34 - 0.14 * math.sqrt(ea)) * (1.35 * rs_rso - 0.35)
    rn = max(0.0, rns - max(0.0, rnl))
    expected_pt = 1.26 * (delta / (delta + gamma)) * (rn / 2.45)

    m = drip.Model(drip.ModelConfig(et="priestley_taylor", dt_seconds=86400.0))
    m.set_params({"latitude_rad": lat_rad, "elevation_m": elev_m, "monthly_albedo": [albedo] * 12, "canopy_max_storage_mm": 0.0})
    st = json.loads(m.state_json())
    st["hrus_state"][0]["soil_moisture_fraction"] = [0.38, 0.38, 0.38]
    m.set_state_json(json.dumps(st))

    out = m.step(0.0, t, temp_min=tmin, temp_max=tmax, solar_rad=rs_w, vapor_press=ea, timestamp="2023-07-15")
    assert np.isclose(out.et_mm[0], expected_pt, atol=1e-10)


def test_verify_green_ampt_implicit_analytical():
    """Verify Green-Ampt satisfies Mein-Larson / Chow-Maidment-Mays implicit F(t) equation."""
    ksat_mm_h = 5.0
    psi_mm = 110.0
    phi = 0.45
    theta0 = 0.20
    dt_h = 1.0

    cfg = drip.ModelConfig(
        canopy="bucket",
        et="passthrough",
        infiltration="green_ampt",
        percolation="linear_bucket",
        transform="passthrough",
        baseflow="linear_reservoir",
        groundwater="passive",
        dt_seconds=3600.0,
    )
    m = drip.Model(cfg)
    m.set_params({
        "canopy_max_storage_mm": 0.0,
        "green_ampt_ksat_mm_h": ksat_mm_h,
        "green_ampt_suction_mm": psi_mm,
        "soil_porosity": [phi, phi, phi],
        "soil_layer_thickness_m": [2.0, 2.0, 2.0],  # Deep layers so theta0 stays close to initial
        "soil_field_capacity": [phi, phi, phi],
        "linear_interflow_k": 0.0,
    })
    st = json.loads(m.state_json())
    st["hrus_state"][0]["soil_moisture_fraction"] = [theta0, theta0, theta0]
    m.set_state_json(json.dumps(st))

    # Step 1 under intense ponded rainfall (60 mm/h > capacity): exact single-step residual must be ~0
    rain_mm = 60.0
    out = m.step(precip_mm=rain_mm, temp_c=15.0, pet=0.0)
    f1 = rain_mm - out.surface_runoff_mm[0]
    m_suction = psi_mm * (phi - theta0)
    residual = f1 - m_suction * math.log((f1 + m_suction) / m_suction) - ksat_mm_h * dt_h
    assert abs(residual) < 1e-8
    assert out.mass_balance_error_m3 < 1e-6


def test_verify_vic_variable_infiltration_analytical():
    """Verify VIC-3L variable infiltration curve matches Liang et al. (1994) Eq. 1-4 identically."""
    thickness_m = [0.2, 0.5, 1.0]
    porosity = [0.40, 0.40, 0.40]
    theta = [0.25, 0.25, 0.25]
    w_max = sum(t * 1000.0 * p for t, p in zip(thickness_m, porosity))
    w = sum(t * 1000.0 * th for t, th in zip(thickness_m, theta))

    for b in [0.1, 0.35, 0.8]:
        i_m = (1.0 + b) * w_max
        i_0 = i_m * (1.0 - (1.0 - w / w_max) ** (1.0 / (1.0 + b)))
        for p in [15.0, 60.0, 400.0]:  # includes both partial and full saturation overflow
            if i_0 + p < i_m:
                expected_q = max(0.0, p - w_max + w + w_max * ((1.0 - (i_0 + p) / i_m) ** (1.0 + b)))
            else:
                expected_q = max(0.0, p - (w_max - w))

            m = drip.Model(drip.ModelConfig(et="passthrough", infiltration="vic_variable_infiltration", transform="passthrough"))
            m.set_params({
                "canopy_max_storage_mm": 0.0,
                "vic_b_infilt": b,
                "soil_layer_thickness_m": thickness_m,
                "soil_porosity": porosity,
            })
            st = json.loads(m.state_json())
            st["hrus_state"][0]["soil_moisture_fraction"] = list(theta)
            m.set_state_json(json.dumps(st))

            out = m.step(precip_mm=p, temp_c=15.0, pet=0.0)
            assert np.isclose(out.surface_runoff_mm[0], expected_q, atol=1e-10)


def test_verify_swat_schaake_hbv_topmodel_infiltration():
    """Verify SWAT CN moisture scaling, Noah-MP Schaake, HBV-beta, and TOPMODEL saturation equations."""
    thickness_m = [0.2, 0.5, 1.0]
    porosity = [0.40, 0.40, 0.40]
    fc = [0.30, 0.30, 0.30]
    wp = [0.10, 0.10, 0.10]
    theta = [0.25, 0.25, 0.25]
    w_max = sum(t * 1000.0 * p for t, p in zip(thickness_m, porosity))
    w_fc = sum(t * 1000.0 * f for t, f in zip(thickness_m, fc))
    w_wp = sum(t * 1000.0 * w0 for t, w0 in zip(thickness_m, wp))
    w_cur = sum(t * 1000.0 * th for t, th in zip(thickness_m, theta))
    deficit = w_max - w_cur
    p_mm = 45.0

    # 1. SWAT Moisture-Dependent CN (Neitsch et al., 2011)
    cn2 = 75.0
    cn1 = cn2 - (20.0 * (100.0 - cn2)) / (100.0 - cn2 + math.exp(2.533 - 0.0636 * (100.0 - cn2)))
    cn3 = cn2 * math.exp(0.00673 * (100.0 - cn2))
    s1 = (25400.0 / cn1) - 254.0
    s3 = (25400.0 / cn3) - 254.0
    sw_frac = (w_cur - w_wp) / (w_max - w_wp)
    s_cur = s1 - (s1 - s3) * sw_frac
    ia = 0.2 * s_cur
    exp_swat = ((p_mm - ia) ** 2) / (p_mm - ia + s_cur)

    # 2. Noah-MP Schaake (1996)
    ksat0 = 2.0e-6
    refkdt = 3.0
    kdt = refkdt * (ksat0 / 2.0e-6)
    i_max = deficit * (1.0 - math.exp(-kdt * 1.0))
    exp_schaake = (p_mm ** 2) / (p_mm + i_max)

    # 3. HBV-96 Beta (Bergstrom, 1992)
    beta = 2.2
    exp_hbv = p_mm * ((w_cur / w_fc) ** beta)

    # 4. TOPMODEL Saturation Excess (Beven & Kirkby, 1979)
    m_top = 0.05
    a_c = math.exp(-(deficit * 1e-3) / m_top)
    max_infil_top = ksat0 * 1000.0 * 86400.0
    exp_top = p_mm * a_c + max(0.0, p_mm - max_infil_top) * (1.0 - a_c)

    for opt, extra_params, expected in [
        ("swat_curve_number", {"scs_curve_number": cn2}, exp_swat),
        ("noah_mp_schaake", {"noah_refkdt": refkdt, "soil_ksat_m_s": [ksat0, ksat0, ksat0]}, exp_schaake),
        ("hbv_beta", {"hbv_beta": beta}, exp_hbv),
        ("topmodel_saturation", {"topmodel_m": m_top, "soil_ksat_m_s": [ksat0, ksat0, ksat0]}, exp_top),
    ]:
        m = drip.Model(drip.ModelConfig(et="passthrough", infiltration=opt, transform="passthrough", dt_seconds=86400.0))
        m.set_params({
            "canopy_max_storage_mm": 0.0,
            "soil_layer_thickness_m": thickness_m,
            "soil_porosity": porosity,
            "soil_field_capacity": fc,
            "soil_wilting_point": wp,
            **extra_params,
        })
        st = json.loads(m.state_json())
        st["hrus_state"][0]["soil_moisture_fraction"] = list(theta)
        m.set_state_json(json.dumps(st))
        out = m.step(precip_mm=p_mm, temp_c=15.0, pet=0.0)
        assert np.isclose(out.surface_runoff_mm[0], expected, atol=1e-10), f"Mismatch in {opt}"


def test_verify_snow_energy_balance_temp_index_and_albedo():
    """Verify Temp-Index melt, 2-layer Energy Balance melt/cold-content/sublimation, and albedo decay."""
    # 1. Temp-Index degree-day melt
    m_ti = drip.Model(drip.ModelConfig(snow="temp_index", et="passthrough", dt_seconds=86400.0))
    m_ti.set_params({"snow_t_thresh_c": 0.5, "snow_melt_factor_mm_c_d": 3.2, "canopy_max_storage_mm": 0.0})
    st = json.loads(m_ti.state_json())
    st["hrus_state"][0]["swe_mm"] = 100.0
    st["hrus_state"][0]["snow_temp_c"] = 0.0
    m_ti.set_state_json(json.dumps(st))

    out_ti = m_ti.step(precip_mm=0.0, temp_c=4.5, pet=0.0)
    expected_melt = 3.2 * (4.5 - 0.5)
    assert np.isclose(out_ti.swe_mm[0], 100.0 - expected_melt, atol=1e-10)

    # 2. EnergyBalance2Layer: analytical radiation + turbulent + sublimation + cold content + fusion + albedo decay
    dt = 86400.0
    swe0 = 100.0
    t_snow0 = -5.0
    t_air = 6.0
    rs = 260.0
    ea = 0.50
    wind = 2.5
    elev_m = 2000.0
    alb_max, alb_min, alb_decay = 0.85, 0.40, 0.10

    # Albedo ages before energy balance when snow_in == 0
    alb1 = alb_min + (alb_max - alb_min) * math.exp(-alb_decay * 1.0)
    sigma = 5.670374e-8
    t_air_k = t_air + 273.15
    t_snow_k = t_snow0 + 273.15
    eps_air = max(0.4, min(1.0, 1.24 * ((ea * 10.0 / t_air_k) ** (1.0 / 7.0))))
    net_rad = rs * (1.0 - alb1) + eps_air * sigma * (t_air_k ** 4) - 0.98 * sigma * (t_snow_k ** 4)
    sensible = 1.225 * 1005.0 * 0.002 * wind * (t_air - t_snow0)
    es_snow = 0.61078 * math.exp(21.875 * t_snow0 / (t_snow0 + 265.5))
    p_atm = 101.3 * (((293.0 - 0.0065 * elev_m) / 293.0) ** 5.26)
    latent = 1.225 * 2_834_000.0 * 0.002 * wind * (0.622 / p_atm) * (ea - es_snow)
    sub_mm = (-latent * dt / 2_834_000.0) if latent < 0.0 else 0.0
    swe_avail = swe0 - sub_mm
    energy_j = (net_rad + sensible + latent) * dt
    cold_j = 2100.0 * swe_avail * (-t_snow0)
    exp_eb_melt = (energy_j - cold_j) / 334_000.0
    exp_swe_final = swe0 - exp_eb_melt - sub_mm

    m_eb = drip.Model(drip.ModelConfig(snow="energy_balance_2layer", et="passthrough", dt_seconds=dt))
    m_eb.set_params({
        "elevation_m": elev_m,
        "snow_albedo_max": alb_max,
        "snow_albedo_min": alb_min,
        "albedo_decay_rate": alb_decay,
        "canopy_max_storage_mm": 0.0,
    })
    st_eb = json.loads(m_eb.state_json())
    st_eb["hrus_state"][0]["swe_mm"] = swe0
    st_eb["hrus_state"][0]["snow_temp_c"] = t_snow0
    st_eb["hrus_state"][0]["snow_albedo"] = alb_max
    m_eb.set_state_json(json.dumps(st_eb))

    out_eb = m_eb.step(precip_mm=0.0, temp_c=t_air, solar_rad=rs, vapor_press=ea, wind_speed=wind, pet=0.0)
    st_after = json.loads(m_eb.state_json())["hrus_state"][0]
    assert np.isclose(st_after["snow_albedo"], alb1, atol=1e-12)
    assert np.isclose(out_eb.swe_mm[0], exp_swe_final, atol=1e-8)
    assert out_eb.mass_balance_error_m3 < 1e-6


def test_verify_percolation_and_baseflow_analytical():
    """Verify Van Genuchten, Brooks-Corey, SWAT percolation, Arno nonlinear & TOPMODEL baseflow."""
    # Single-layer soil with zero baseflow to isolate exact percolation flux into passive aquifer
    thick_m = 1.0
    phi, theta_fc, theta_res = 0.45, 0.25, 0.05
    theta0 = 0.35
    ksat_m_s = 1.0e-5
    ksat_mm_s = ksat_m_s * 1000.0
    dt = 3600.0  # 1 hour = 1 sub-step so analytical rate * dt is exact!
    se = (theta0 - theta_res) / (phi - theta_res)

    # 1. Brooks-Corey (1964)
    lam = 0.35
    exp_bc = ksat_mm_s * (se ** ((2.0 + 3.0 * lam) / lam)) * dt

    # 2. Mualem-van Genuchten (1980)
    n_vg = 1.6
    m_vg = 1.0 - 1.0 / n_vg
    exp_vg = ksat_mm_s * math.sqrt(se) * ((1.0 - (1.0 - se ** (1.0 / m_vg)) ** m_vg) ** 2) * dt

    # 3. SWAT storage routing (Neitsch et al., 2011)
    tt_sec = (phi - theta_fc) * (thick_m * 1000.0) / ksat_mm_s
    exp_swat_perc = ((theta0 - theta_fc) * 1000.0) * (1.0 - math.exp(-dt / tt_sec))

    for opt, extra, exp_drain in [
        ("brooks_corey", {"soil_brooks_corey_lambda": [lam]}, exp_bc),
        ("van_genuchten", {"soil_van_genuchten_n": [n_vg]}, exp_vg),
        ("swat_storage_routing", {}, exp_swat_perc),
    ]:
        cfg = drip.ModelConfig(
            et="passthrough",
            percolation=opt,
            baseflow="linear_reservoir",
            groundwater="passive",
            routing="lumped_lag",
            dt_seconds=dt,
        )
        m = drip.Model(cfg)
        m.set_params({
            "soil_layer_thickness_m": [thick_m],
            "soil_porosity": [phi],
            "soil_field_capacity": [theta_fc],
            "soil_residual_moisture": [theta_res],
            "soil_ksat_m_s": [ksat_m_s],
            "linear_interflow_k": 0.0,
            "lag_steps": 0,
            **extra,
        })
        st = json.loads(m.state_json())
        st["hrus_state"][0]["soil_moisture_fraction"] = [theta0]
        m.set_state_json(json.dumps(st))

        out = m.step(precip_mm=0.0, temp_c=15.0, pet=0.0)
        theta1 = json.loads(m.state_json())["hrus_state"][0]["soil_moisture_fraction"][0]
        actual_drain_mm = (theta0 - theta1) * thick_m * 1000.0
        assert np.isclose(actual_drain_mm, exp_drain, atol=1e-10), f"Mismatch in {opt}"

    # 4. Arno two-regime nonlinear baseflow & TOPMODEL exponential baseflow
    d1, d2, d3, d4 = 12.0, 0.60, 0.25, 2.5
    max_s = (phi - theta_res) * 1000.0
    for s_frac in [0.40, 0.60, 0.85]:  # below d2, exactly at d2, and above d2
        th_test = theta_res + s_frac * (phi - theta_res)
        if s_frac <= d2:
            exp_arno = (d1 * d3 / d2) * s_frac
        else:
            exp_arno = d1 * d3 + d1 * (1.0 - d3) * (((s_frac - d2) / (1.0 - d2)) ** d4)

        m_a = drip.Model(drip.ModelConfig(et="passthrough", percolation="linear_bucket", baseflow="arno", groundwater="passive", dt_seconds=86400.0))
        m_a.set_params({
            "soil_layer_thickness_m": [thick_m],
            "soil_porosity": [phi],
            "soil_field_capacity": [phi],  # no percolation drain
            "soil_residual_moisture": [theta_res],
            "arno_d1": d1,
            "arno_d2": d2,
            "arno_d3": d3,
            "arno_d4": d4,
        })
        st = json.loads(m_a.state_json())
        st["hrus_state"][0]["soil_moisture_fraction"] = [th_test]
        m_a.set_state_json(json.dumps(st))
        m_a.step(0.0, 15.0, pet=0.0)
        th_after = json.loads(m_a.state_json())["hrus_state"][0]["soil_moisture_fraction"][0]
        assert np.isclose((th_test - th_after) * 1000.0, exp_arno, atol=1e-10)

    # TOPMODEL baseflow Q_b = exp(ln_te - ti_mean) * exp(-S_def / m) * 1000
    m_top_val, ln_te, ti_mean = 0.08, -2.5, 7.5
    s_def_m = (max_s - (0.30 - theta_res) * 1000.0) * 1e-3
    exp_top_bf = math.exp(ln_te - ti_mean) * math.exp(-s_def_m / m_top_val) * 1000.0
    m_t = drip.Model(drip.ModelConfig(et="passthrough", percolation="linear_bucket", baseflow="topmodel", groundwater="passive", dt_seconds=86400.0))
    m_t.set_params({
        "soil_layer_thickness_m": [thick_m],
        "soil_porosity": [phi],
        "soil_field_capacity": [phi],
        "soil_residual_moisture": [theta_res],
        "topmodel_m": m_top_val,
        "topmodel_ln_te": ln_te,
        "topmodel_ti_mean": ti_mean,
    })
    st = json.loads(m_t.state_json())
    st["hrus_state"][0]["soil_moisture_fraction"] = [0.30]
    m_t.set_state_json(json.dumps(st))
    m_t.step(0.0, 15.0, pet=0.0)
    th_after = json.loads(m_t.state_json())["hrus_state"][0]["soil_moisture_fraction"][0]
    assert np.isclose((0.30 - th_after) * 1000.0, exp_top_bf, atol=1e-10)


def test_verify_darcy_and_dupuit_forchheimer_analytical():
    """Verify Dupuit-Forchheimer unconfined lateral flow Q = K*W*(b1² - b2²)/(2L) & RIV conductance."""
    # Two adjacent 1 km² cells over horizontal bedrock (400 m) with heads 420 m (b1=20 m) and 410 m (b2=10 m)
    k_m_s = 1.0e-4
    dx = 1000.0
    sy = 0.20
    dt = 3600.0

    cfg = drip.ModelConfig(
        et="passthrough",
        percolation="linear_bucket",
        baseflow="linear_reservoir",
        groundwater="linear_reservoir",
        lateral_gw="topographic_boussinesq",
        stream_aquifer="one_way_gaining",
        routing="lumped_lag",
        dt_seconds=dt,
    )
    m = drip.create_grid_model(shape=(1, 2), dx_m=dx, dy_m=dx, config=cfg)
    m.set_params({
        "linear_interflow_k": 0.0,
        "baseflow_k": 0.0,
        "soil_porosity": [0.45, 0.45, 0.45],
        "soil_field_capacity": [0.45, 0.45, 0.45],
        "bedrock_elevation_m": 400.0,
        "specific_yield": sy,
        "hydraulic_conductivity_m_s": k_m_s,
        "bed_conductance_m2_s": 0.0,
    })
    st = json.loads(m.state_json())
    # b1 = 20 m -> storage = 20 * 0.20 * 1000 = 4000 mm; b2 = 10 m -> storage = 2000 mm
    st["aquifer_state"][0]["storage_mm"] = 4000.0
    st["aquifer_state"][0]["head_m"] = 420.0
    st["aquifer_state"][1]["storage_mm"] = 2000.0
    st["aquifer_state"][1]["head_m"] = 410.0
    m.set_state_json(json.dumps(st))

    out = m.step(np.zeros((1, 2)), np.full((1, 2), 15.0), pet=np.zeros((1, 2)))
    st_after = json.loads(m.state_json())

    # Exact Dupuit-Forchheimer analytical discharge: Q = K * W * (b1² - b2²) / (2 * L)
    expected_vol_m3 = k_m_s * dx * ((20.0 ** 2) - (10.0 ** 2)) / (2.0 * dx) * dt
    expected_delta_mm = (expected_vol_m3 / (dx * dx)) * 1000.0

    assert np.isclose(4000.0 - st_after["aquifer_state"][0]["storage_mm"], expected_delta_mm, atol=1e-10)
    assert np.isclose(st_after["aquifer_state"][1]["storage_mm"] - 2000.0, expected_delta_mm, atol=1e-10)
    assert out.mass_balance_error_m3 < 1e-6

    # MODFLOW RIV conductance stream-aquifer exchange: Q = C * (h_aq - h_stage) (gaining & losing)
    cond = 0.05  # m²/s
    bed_elev = 450.0
    cfg_riv = drip.ModelConfig(
        et="passthrough",
        baseflow="linear_reservoir",
        groundwater="linear_reservoir",
        stream_aquifer="riverbed_conductance",
        routing="lumped_lag",
        dt_seconds=dt,
    )
    m_riv = drip.create_distributed_model(
        cfg_riv,
        subbasins=[{"name": "Valley", "area_km2": 1.0, "reach_idx": 0}],
        reaches=[{"reach_idx": 0, "downstream": None, "routing": "lumped_lag"}],
        params={
            "linear_interflow_k": 0.0,
            "baseflow_k": 0.0,
            "soil_porosity": [0.45, 0.45, 0.45],
            "soil_field_capacity": [0.45, 0.45, 0.45],
            "bedrock_elevation_m": 440.0,
            "bed_elevation_m": bed_elev,
            "specific_yield": 0.20,
            "bed_conductance_m2_s": cond,
            "lag_steps": 0,
            "initial_reach_storage_m3": 0.0,
        },
    )
    st_r = json.loads(m_riv.state_json())
    # Gaining: h_aq = 460 m, h_stage = 450 m (empty reach) -> Q = 0.05 * (460 - 450) = +0.50 m³/s
    st_r["aquifer_state"][0]["storage_mm"] = 4000.0
    st_r["aquifer_state"][0]["head_m"] = 460.0
    m_riv.set_state_json(json.dumps(st_r))
    out_gain = m_riv.step(0.0, 15.0, pet=0.0)
    assert np.isclose(out_gain.outlet_streamflow_m3_s, cond * (460.0 - bed_elev), atol=1e-10)
    assert out_gain.mass_balance_error_m3 < 1e-6

    # Losing: h_aq = 445 m, h_stage = 450 m, inflow = 2.0 m³/s -> loss = 0.25 m³/s -> out = 1.75 m³/s
    st_r["aquifer_state"][0]["storage_mm"] = 1000.0  # 1000 mm / 0.20 = 5 m above 440 -> 445 m
    st_r["aquifer_state"][0]["head_m"] = 445.0
    m_riv.set_state_json(json.dumps(st_r))
    out_lose = m_riv.step(0.0, 15.0, pet=0.0, reach_inflows={0: 2.0})
    assert np.isclose(out_lose.outlet_streamflow_m3_s, 2.0 + cond * (445.0 - bed_elev), atol=1e-10)
    assert out_lose.mass_balance_error_m3 < 1e-6


def test_verify_hydraulics_kw_mc_reservoir_analytical():
    """Verify Kinematic Wave equilibrium, Muskingum-Cunge celerity, and Weir/Orifice stage-discharge."""
    # 1. Overland Kinematic Wave equilibrium under constant uniform rainfall i:
    # Steady depth satisfies (S0^0.5 / n) * h_m^(5/3) = i_m_s * L -> h_eq_m = (i_m_s * L * n / sqrt(S0))^(3/5)
    s0, n_ov, l_m = 0.01, 0.05, 100.0
    i_mm_h = 36.0  # 1e-5 m/s
    dt_ov = 300.0  # 5-min step
    i_m_s = (i_mm_h * 1e-3) / 3600.0
    expected_h_eq_mm = ((i_m_s * l_m * n_ov / math.sqrt(s0)) ** 0.6) * 1000.0

    m_kw = drip.Model(drip.ModelConfig(
        et="passthrough",
        infiltration="curve_number",
        transform="kinematic_wave",
        baseflow="linear_reservoir",
        groundwater="passive",
        routing="lumped_lag",
        dt_seconds=dt_ov,
    ))
    m_kw.set_params({
        "canopy_max_storage_mm": 0.0,
        "impervious_fraction": 1.0,
        "linear_interflow_k": 0.0,
        "slope": s0,
        "overland_manning_n": n_ov,
        "flow_length_m": l_m,
        "lag_steps": 0,
    })
    p_step_mm = i_mm_h * (dt_ov / 3600.0)
    res_kw = m_kw.run(np.full(120, p_step_mm), np.full(120, 18.0), pet=np.zeros(120))
    st_kw = json.loads(m_kw.state_json())["hrus_state"][0]
    assert np.isclose(st_kw["overland_storage_mm"], expected_h_eq_mm, rtol=1e-4)
    assert res_kw.cumulative_balance_error_m3 < 1e-4

    # 2. Channel Kinematic Wave steady-state Manning normal depth (rectangular channel z=0)
    b_ch, s_ch, n_ch, dx_ch = 10.0, 0.002, 0.03, 5000.0
    q_steady = 25.0  # m³/s
    # Solve Manning Q = (1/n) * (b*y) * (b*y/(b+2y))^(2/3) * sqrt(S0) via bisection
    lo, hi = 0.01, 20.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        a_m = b_ch * mid
        rh_m = a_m / (b_ch + 2.0 * mid)
        q_m = (1.0 / n_ch) * a_m * (rh_m ** (2.0 / 3.0)) * math.sqrt(s_ch)
        if q_m < q_steady:
            lo = mid
        else:
            hi = mid
    y_norm = 0.5 * (lo + hi)
    expected_ch_storage = b_ch * y_norm * dx_ch

    dt_ch = 600.0
    m_ch = drip.Model(drip.ModelConfig(
        et="passthrough",
        baseflow="linear_reservoir",
        routing="kinematic_wave",
        groundwater="passive",
        dt_seconds=dt_ch,
    ))
    m_ch.set_params({
        "canopy_max_storage_mm": 0.0,
        "linear_interflow_k": 0.0,
        "soil_porosity": [0.45, 0.45, 0.45],
        "soil_field_capacity": [0.45, 0.45, 0.45],
        "bottom_width_m": b_ch,
        "side_slope": 0.0,
        "reach_slope": s_ch,
        "manning_n": n_ch,
        "length_m": dx_ch,
        "bed_conductance_m2_s": 0.0,
        "initial_reach_storage_m3": 0.0,
    })
    res_ch = m_ch.run(
        np.zeros(200),
        np.full(200, 15.0),
        pet=np.zeros(200),
        reach_inflows=np.full((200, 1), q_steady),
    )
    st_ch = json.loads(m_ch.state_json())["reach_state"][0]
    assert np.isclose(res_ch.streamflow_m3_s[-1], q_steady, rtol=1e-5)
    # KinematicWave evaluates Manning on predictor storage (S_end + Q*dt)
    assert np.isclose(st_ch["storage_m3"] + q_steady * dt_ch, expected_ch_storage, rtol=1e-5)

    # 3. Level-Pool Reservoir steady-state broad-crested weir + submerged orifice rating curve
    area_res = 200_000.0
    bed_elev = 500.0
    crest_elev = 505.0
    c_w, l_w = 1.70, 10.0
    q_in_weir = 17.0  # H_weir = (17 / (1.7 * 10))^(2/3) = 1.0 m -> head = 506.0 m -> S = 6 * 200,000 = 1.2e6 m³
    exp_s_weir = (crest_elev - bed_elev + (q_in_weir / (c_w * l_w)) ** (2.0 / 3.0)) * area_res

    m_weir = drip.Model(drip.ModelConfig(
        et="passthrough",
        baseflow="linear_reservoir",
        routing="level_pool_reservoir",
        groundwater="passive",
        dt_seconds=3600.0,
    ))
    m_weir.set_params({
        "canopy_max_storage_mm": 0.0,
        "linear_interflow_k": 0.0,
        "soil_porosity": [0.45, 0.45, 0.45],
        "soil_field_capacity": [0.45, 0.45, 0.45],
        "bed_conductance_m2_s": 0.0,
        "reservoir_area_m2": area_res,
        "bed_elevation_m": bed_elev,
        "weir_crest_elev_m": crest_elev,
        "weir_length_m": l_w,
        "weir_coeff": c_w,
        "orifice_area_m2": 0.0,
        "initial_reach_storage_m3": 1_000_000.0,
    })
    res_w = m_weir.run(np.zeros(250), np.full(250, 15.0), pet=np.zeros(250), reach_inflows=np.full((250, 1), q_in_weir))
    s_w = json.loads(m_weir.state_json())["reach_state"][0]["storage_m3"]
    assert np.isclose(res_w.streamflow_m3_s[-1], q_in_weir, rtol=1e-5)
    assert np.isclose(s_w, exp_s_weir, rtol=1e-5)

    # Submerged orifice: Q = Cd * A * sqrt(2*g*H_o) -> H_o = Q² / (2*g*Cd²*A²)
    c_d, a_o, o_elev = 0.62, 1.5, 501.0
    q_in_orif = 6.0
    h_o_eq = (q_in_orif ** 2) / (2.0 * 9.80665 * (c_d ** 2) * (a_o ** 2))
    exp_s_orif = (o_elev - bed_elev + h_o_eq) * area_res

    m_orif = drip.Model(drip.ModelConfig(
        et="passthrough",
        baseflow="linear_reservoir",
        routing="level_pool_reservoir",
        groundwater="passive",
        dt_seconds=3600.0,
    ))
    m_orif.set_params({
        "canopy_max_storage_mm": 0.0,
        "linear_interflow_k": 0.0,
        "soil_porosity": [0.45, 0.45, 0.45],
        "soil_field_capacity": [0.45, 0.45, 0.45],
        "bed_conductance_m2_s": 0.0,
        "reservoir_area_m2": area_res,
        "bed_elevation_m": bed_elev,
        "weir_crest_elev_m": 550.0,  # Above water surface so only orifice discharges
        "orifice_center_elev_m": o_elev,
        "orifice_area_m2": a_o,
        "orifice_coeff": c_d,
        "initial_reach_storage_m3": 400_000.0,
    })
    res_o = m_orif.run(np.zeros(400), np.full(400, 15.0), pet=np.zeros(400), reach_inflows=np.full((400, 1), q_in_orif))
    s_o = json.loads(m_orif.state_json())["reach_state"][0]["storage_m3"]
    assert np.isclose(res_o.streamflow_m3_s[-1], q_in_orif, rtol=1e-4)
    assert np.isclose(s_o, exp_s_orif, rtol=1e-4)

    # 4. Muskingum-Cunge single-step exact Cunge (1969) coefficient verification
    b_mc, s_mc, n_mc, dx_mc, dt_mc = 15.0, 0.001, 0.035, 6000.0, 3600.0
    q0_mc, q1_mc = 10.0, 40.0
    y_mc = ((q1_mc * n_mc) / (b_mc * math.sqrt(s_mc))) ** 0.6
    v_mc = q1_mc / (b_mc * y_mc)
    c_mc = (5.0 / 3.0) * v_mc
    k_mc = dx_mc / c_mc
    x_mc = max(0.0, min(0.49, 0.5 * (1.0 - q1_mc / (b_mc * s_mc * c_mc * dx_mc))))
    den_mc = 2.0 * k_mc * (1.0 - x_mc) + dt_mc
    c1 = (dt_mc - 2.0 * k_mc * x_mc) / den_mc
    c2 = (dt_mc + 2.0 * k_mc * x_mc) / den_mc
    c3 = (2.0 * k_mc * (1.0 - x_mc) - dt_mc) / den_mc
    exp_q1_mc = max(0.0, c1 * q1_mc + c2 * q0_mc + c3 * q0_mc)

    m_mc = drip.Model(drip.ModelConfig(
        et="passthrough",
        baseflow="linear_reservoir",
        routing="muskingum_cunge",
        groundwater="passive",
        dt_seconds=dt_mc,
    ))
    m_mc.set_params({
        "canopy_max_storage_mm": 0.0,
        "linear_interflow_k": 0.0,
        "soil_porosity": [0.45, 0.45, 0.45],
        "soil_field_capacity": [0.45, 0.45, 0.45],
        "bed_conductance_m2_s": 0.0,
        "bottom_width_m": b_mc,
        "side_slope": 0.0,
        "reach_slope": s_mc,
        "manning_n": n_mc,
        "length_m": dx_mc,
        "initial_reach_flow_m3_s": q0_mc,
        "initial_reach_storage_m3": 500_000.0,
    })
    # Prime history with steady q0_mc, then jump to q1_mc
    m_mc.step(0.0, 15.0, pet=0.0, reach_inflows={0: q0_mc})
    out_mc = m_mc.step(0.0, 15.0, pet=0.0, reach_inflows={0: q1_mc})
    assert np.isclose(out_mc.outlet_streamflow_m3_s, exp_q1_mc, atol=1e-6)


def test_verify_gash_canopy_analytical():
    """Verify Gash (1979) analytical canopy saturation threshold P' and interception loss."""
    lai = 4.0
    s_leaf, s_wood, k_ext = 0.25, 0.20, 0.50
    p_t, r_bar, ew_bar = 0.05, 4.0, 0.40

    s_can = s_leaf * lai + s_wood  # 1.20 mm
    p_gap = math.exp(-k_ext * lai)
    denom = 1.0 - p_gap - p_t
    p_prime = -(r_bar * s_can / ew_bar) * math.log(1.0 - (ew_bar / r_bar) / denom)

    for rain_mm in [0.8 * p_prime, 3.0 * p_prime]:
        if rain_mm < p_prime:
            interception = denom * rain_mm
        else:
            interception = denom * p_prime + (ew_bar / r_bar) * (rain_mm - p_prime)
        exp_storage = min(s_can, interception)
        exp_throughfall = rain_mm - exp_storage

        m = drip.Model(drip.ModelConfig(
            canopy="gash",
            et="passthrough",
            infiltration="curve_number",
            transform="passthrough",
            dt_seconds=86400.0,
        ))
        m.set_params({
            "monthly_lai": [lai] * 12,
            "specific_leaf_storage_mm": s_leaf,
            "storage_wood_mm": s_wood,
            "canopy_k_extinction": k_ext,
            "stemflow_fraction": p_t,
            "gash_r_bar_mm_h": r_bar,
            "gash_evap_wet_mm_h": ew_bar,
            "impervious_fraction": 1.0,  # 100% of throughfall becomes surface_runoff_mm
        })
        out = m.step(precip_mm=rain_mm, temp_c=15.0, pet=0.0, month=7)
        can_s = json.loads(m.state_json())["hrus_state"][0]["canopy_storage_mm"]
        assert np.isclose(can_s, exp_storage, atol=1e-10)
        assert np.isclose(out.surface_runoff_mm[0], exp_throughfall, atol=1e-10)
        assert out.mass_balance_error_m3 < 1e-6

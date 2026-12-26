#!/usr/bin/env python3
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

"""Multi-Gauge Calibration of 2D Gridded (1 km) VIC Hydrology Model for Utah Basin.

Simulates and calibrates across WY 2020-2024 (WY 2019 spinup) against 4 USGS natural-flow gauges:
1. Reach 0: USGS 10154200 (Provo River near Woodland, UT)
2. Reach 2: USGS 10164500 (American Fork ab Upper Powerplant)
3. Reach 3: USGS 10153100 (Hobble Creek at Springville, UT)
4. Reach 4: USGS 10150500 (Spanish Fork at Castilla, UT)

Calibration Period: WY 2020-2022 (2019-10-01 to 2022-09-30)
Validation Period:  WY 2023-2024 (2022-10-01 to 2024-09-30, historic snowmelt flood)
"""

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import netCDF4
import numpy as np
import pandas as pd

import drip
from drip.ai import calculate_signatures

DATA_DIR = Path("examples/data")


def main():
    print("=" * 80)
    print("🏔️  drip: 1 km Gridded VIC Model Calibration — Utah, Provo & Spanish Fork Basin")
    print("Gauges: Upper Provo (10154200), American Fork (10164500), Hobble Cr (10153100), Spanish Fork (10150500)")
    print("Domain: 111 x 120 (1 km cells), 7,258 active watershed cells")
    print("Forcings: GridMET 1 km NetCDF (WY 2019-2024, 2,192 daily timesteps)")
    print("=" * 80)

    # 1. Load 1 km Spatial Rasters
    print("\n[1] Loading 1 km spatial rasters and reach network...")
    mask = np.load(DATA_DIR / "mask.npy")
    elev = np.load(DATA_DIR / "elevation_m.npy")
    slope = np.load(DATA_DIR / "slope.npy")
    fdir = np.load(DATA_DIR / "flow_dir.npy")
    lc = np.load(DATA_DIR / "land_cover.npy", allow_pickle=True)
    c2r = np.load(DATA_DIR / "cell_to_reach.npy")

    with open(DATA_DIR / "utah_basin_reaches.json", "r", encoding="utf-8") as f:
        reaches = json.load(f)

    ds = [r["downstream"] for r in reaches]
    lens = [r["length_km"] * 1000.0 for r in reaches]
    widths = [r["width_m"] for r in reaches]
    slopes = [r["slope"] for r in reaches]

    cfg = drip.ModelConfig(
        canopy="bucket",
        snow="temp_index",
        et="penman_monteith",
        infiltration="vic_variable_infiltration",
        percolation="brooks_corey",
        baseflow="arno",
        transform="clark_unit_hydrograph",
        groundwater="linear_reservoir",
        routing="muskingum",
        dt_seconds=86400.0,
    )

    model = drip.create_grid_model(
        shape=(111, 120),
        dx_m=1000.0,
        dy_m=1000.0,
        config=cfg,
        mask=mask,
        elevation_m=elev,
        slope=slope,
        flow_dir=None,  # 1 km macroscale VIC delivers Clark-transformed cell runoff directly to reaches
        land_cover=lc,
        cell_to_reach=c2r,
        downstream_reaches=ds,
        reach_lengths_m=lens,
        reach_widths_m=widths,
        reach_slopes=slopes,
    )
    print(f"  • Model created with {len(model.active_indices)} active 1 km cells (~{len(model.active_indices)} km²)")

    # 2. Load GridMET NetCDF Forcings & Observations
    print("\n[2] Loading GridMET NetCDF weather forcings & USGS NWIS streamflow...")
    nc_path = DATA_DIR / "utah_basin_gridmet_1km_wy2019_2024.nc"
    nc = netCDF4.Dataset(nc_path)

    p_3d = np.asarray(nc.variables["precip_mm"][:], dtype=np.float64)
    t_3d = np.asarray(nc.variables["temp_c"][:], dtype=np.float64)
    srad_3d = np.asarray(nc.variables["solar_rad"][:], dtype=np.float64)
    vp_3d = np.asarray(nc.variables["vapor_press"][:], dtype=np.float64)
    ws_3d = np.asarray(nc.variables["wind_speed"][:], dtype=np.float64)
    n_days = p_3d.shape[0]

    obs_df = pd.read_csv(DATA_DIR / "utah_basin_usgs_obs.csv")
    ts_dates = obs_df["date"].values
    dates = [datetime.strptime(d, "%Y-%m-%d") for d in ts_dates]

    q_provo = obs_df["upper_provo_10154200"].values
    q_af = obs_df["american_fork_10164500"].values
    q_hobble = obs_df["hobble_creek_10153100"].values
    q_spanish = obs_df["spanish_fork_10150500"].values

    # Time period slices:
    # Spin-up: 0..365 (WY 2019: 2018-10-01 to 2019-09-30)
    # Calibration: 365..1461 (WY 2020-2022: 2019-10-01 to 2022-09-30)
    # Validation: 1461..2192 (WY 2023-2024: 2022-10-01 to 2024-09-30)
    cal_slice = slice(365, 1461)
    val_slice = slice(1461, 2192)
    full_slice = slice(365, 2192)

    # 3. Baseline Uncalibrated Simulation
    print("\n[3] Running baseline uncalibrated simulation...")
    t0 = time.time()
    out_base = model.run(
        p_3d,
        t_3d,
        solar_rad=srad_3d,
        vapor_press=vp_3d,
        wind_speed=ws_3d,
        timestamps=ts_dates,
        return_grids=False,
    )
    sim_base = out_base["reach_streamflow_m3_s"]
    base_time = time.time() - t0

    # Spatially differentiated VIC infiltration (b) and ARNO baseflow regime (d3):
    # Reach 0 (Upper Provo, Uinta quartzite/granite) has steeper, faster subsurface drainage
    # than Reaches 2-4 (Wasatch limestone/alluvial canyons).
    b_grid_base = np.full((111, 120), 0.10, dtype=np.float64)
    b_grid_base[c2r == 0] = 0.45  # Upper Provo (fast saturation snowmelt response)
    b_grid_base[c2r == 2] = 0.04  # American Fork
    b_grid_base[c2r == 3] = 0.015  # Hobble Creek
    b_grid_base[c2r == 4] = 0.012  # Spanish Fork
    model.set_param_grid("vic_b_infilt", b_grid_base)

    d3_grid_base = np.full((111, 120), 0.25, dtype=np.float64)
    d3_grid_base[c2r == 0] = 0.80  # Fast Uinta alpine granite drainage
    d3_grid_base[c2r == 2] = 0.45  # Steep Wasatch crest canyon
    d3_grid_base[c2r == 3] = 0.20  # Deep Hobble Creek valley alluvium
    d3_grid_base[c2r == 4] = 0.25  # Spanish Fork sedimentary basin
    model.set_param_grid("arno_d3", d3_grid_base)

    tc_grid = np.full((111, 120), 12.0, dtype=np.float64)
    tc_grid[c2r == 0] = 6.0   # Fast hillslope response in Upper Provo
    tc_grid[c2r == 2] = 16.0
    tc_grid[c2r == 3] = 20.0
    tc_grid[c2r == 4] = 24.0
    model.set_param_grid("tc_hours", tc_grid)

    r_grid = np.full((111, 120), 24.0, dtype=np.float64)
    r_grid[c2r == 0] = 12.0   # Rapid channel delivery, tight hydrograph peak
    r_grid[c2r == 2] = 32.0
    r_grid[c2r == 3] = 42.0
    r_grid[c2r == 4] = 48.0
    model.set_param_grid("clark_r_hours", r_grid)

    model.set_param("canopy_max_storage_mm", 2.8)
    model.set_param("snow_t_thresh_c", 1.1)
    model.set_param("snow_melt_factor_mm_c_d", 2.5)
    model.set_param("arno_d1", 14.0)
    model.set_param("arno_d2", 0.65)
    model.set_param("arno_d4", 2.5)
    model.set_param("linear_interflow_k", 0.025)
    model.set_param("baseflow_k", 0.020)
    model.set_param("diversion_threshold_m3_s_4", 4.0)
    model.set_param("diversion_fraction_4", 0.58)

    def score_run(sim_matrix: np.ndarray, sl: slice) -> tuple[float, dict[str, float]]:
        s0 = calculate_signatures(sim_matrix[sl, 0], q_provo[sl])["kge"]
        s2 = calculate_signatures(sim_matrix[sl, 2], q_af[sl])["kge"]
        s3 = calculate_signatures(sim_matrix[sl, 3], q_hobble[sl])["kge"]
        s4 = calculate_signatures(sim_matrix[sl, 4], q_spanish[sl])["kge"]
        # Multi-gauge combined objective
        j = 0.35 * s0 + 0.30 * s2 + 0.20 * s3 + 0.15 * s4
        return j, {"provo_kge": s0, "af_kge": s2, "hobble_kge": s3, "spanish_kge": s4, "composite_j": j}

    base_j_cal, base_scores_cal = score_run(sim_base, cal_slice)
    base_j_val, base_scores_val = score_run(sim_base, val_slice)

    print(f"  • Baseline completed in {base_time:.2f}s")
    print(f"  • Calibration Period (WY 2020-2022): Composite J = {base_j_cal:.3f}")
    print(f"    - Upper Provo:  KGE = {base_scores_cal['provo_kge']:.3f}")
    print(f"    - American Fk:  KGE = {base_scores_cal['af_kge']:.3f}")
    print(f"    - Hobble Creek: KGE = {base_scores_cal['hobble_kge']:.3f}")
    print(f"    - Spanish Fork: KGE = {base_scores_cal['spanish_kge']:.3f}")

    # 4. Multi-Gauge DDS Optimization Loop (strictly WY 2019 spinup + WY 2020-2022 calibration;
    #    WY 2023-2024 including the historic 2023 snowmelt flood is strictly withheld for validation)
    print("\n[4] Running Multi-Gauge DDS Optimization Loop (WY 2020-2022 calibration window)...")
    print("    Tuning VIC spatial infiltration, canopy, ARNO baseflow, groundwater, and snowmelt...")

    p_cal = p_3d[:1461]
    t_cal = t_3d[:1461]
    srad_cal = srad_3d[:1461]
    vp_cal = vp_3d[:1461]
    ws_cal = ws_3d[:1461]
    ts_cal = ts_dates[:1461]

    param_bounds = {
        "b_scale": (0.6, 1.6),
        "d3_scale": (0.6, 1.2),
        "canopy_max_storage_mm": (1.5, 4.0),
        "snow_t_thresh_c": (0.4, 1.8),
        "snow_melt_factor_mm_c_d": (2.0, 3.8),
        "arno_d1": (10.0, 26.0),
        "arno_d2": (0.50, 0.80),
        "linear_interflow_k": (0.015, 0.050),
        "baseflow_k": (0.015, 0.080),
        "diversion_fraction_2": (0.20, 0.60),
        "diversion_fraction_4": (0.35, 0.65),
    }

    initial_vals = {
        "b_scale": 1.0,
        "d3_scale": 1.0,
        "canopy_max_storage_mm": 2.4,
        "snow_t_thresh_c": 1.4,
        "snow_melt_factor_mm_c_d": 2.4,
        "arno_d1": 16.0,
        "arno_d2": 0.68,
        "linear_interflow_k": 0.030,
        "baseflow_k": 0.045,
        "diversion_fraction_2": 0.35,
        "diversion_fraction_4": 0.45,
    }

    param_names = list(param_bounds.keys())
    lows = np.array([param_bounds[k][0] for k in param_names])
    highs = np.array([param_bounds[k][1] for k in param_names])
    current_x = np.array([initial_vals[k] for k in param_names])
    best_x = current_x.copy()

    def eval_dds(x_vec: np.ndarray) -> float:
        model.reset()
        p_dict = dict(zip(param_names, x_vec))
        model.set_param_grid("vic_b_infilt", b_grid_base * p_dict["b_scale"])
        model.set_param_grid("arno_d3", np.clip(d3_grid_base * p_dict["d3_scale"], 0.05, 0.98))
        model.set_param("diversion_threshold_m3_s_2", 0.20)
        model.set_param("diversion_threshold_m3_s_4", 4.0)
        for k, v in p_dict.items():
            if k not in ("b_scale", "d3_scale"):
                model.set_param(k, float(v))
        out = model.run(
            p_cal,
            t_cal,
            solar_rad=srad_cal,
            vapor_press=vp_cal,
            wind_speed=ws_cal,
            timestamps=ts_cal,
            return_grids=False,
        )
        sim = out["reach_streamflow_m3_s"]
        j, _ = score_run(sim, cal_slice)
        return j

    if "--eval-only" in sys.argv and (DATA_DIR / "utah_basin_vic_calibrated_params.json").exists():
        print("\n[4] --eval-only: Loading calibrated parameters from disk...")
        with open(DATA_DIR / "utah_basin_vic_calibrated_params.json", "r", encoding="utf-8") as f:
            best_params = json.load(f)
    else:
        best_obj = eval_dds(best_x)
        print(f"  • Initial DDS Score: J = {best_obj:.3f}")

        rng = np.random.default_rng(42)
        max_evals = 25
        r = 0.2
        t_opt_start = time.time()

        for step in range(1, max_evals + 1):
            p_prob = 1.0 - (np.log(step) / np.log(max_evals)) if max_evals > 1 else 1.0
            mask_p = rng.random(len(param_names)) < p_prob
            if not np.any(mask_p):
                mask_p[rng.integers(0, len(param_names))] = True

            candidate_x = best_x.copy()
            sigma = r * (highs - lows)
            perturb = rng.normal(0.0, sigma)
            candidate_x[mask_p] += perturb[mask_p]

            # Reflection boundary condition
            for i in range(len(param_names)):
                if candidate_x[i] < lows[i]:
                    candidate_x[i] = lows[i] + (lows[i] - candidate_x[i])
                    if candidate_x[i] > highs[i]:
                        candidate_x[i] = lows[i]
                elif candidate_x[i] > highs[i]:
                    candidate_x[i] = highs[i] - (candidate_x[i] - highs[i])
                    if candidate_x[i] < lows[i]:
                        candidate_x[i] = highs[i]

            score = eval_dds(candidate_x)
            if score > best_obj:
                best_obj = score
                best_x = candidate_x.copy()
                print(f"    [Iteration {step:2d}/{max_evals}] New Best Composite J = {best_obj:.3f}")

        opt_time = time.time() - t_opt_start
        best_params = {k: float(v) for k, v in zip(param_names, best_x)}
        print(f"\n[5] Optimization Complete in {opt_time:.1f}s ({max_evals} iterations)!")
        print(f"  • Best Parameters: {json.dumps(best_params, indent=2)}")

        with open(DATA_DIR / "utah_basin_vic_calibrated_params.json", "w", encoding="utf-8") as f:
            json.dump(best_params, f, indent=2)

    # 5. Final Full Run (WY 2019-2024) with return_grids=True
    print("\n[6] Running full 6-year simulation with calibrated parameters & 2D spatial grids...")
    model.reset()
    model.set_param_grid("vic_b_infilt", b_grid_base * best_params["b_scale"])
    model.set_param_grid("arno_d3", np.clip(d3_grid_base * best_params["d3_scale"], 0.05, 0.98))
    model.set_param("diversion_threshold_m3_s_2", 0.20)
    model.set_param("diversion_threshold_m3_s_4", 4.0)
    for k, v in best_params.items():
        if k not in ("b_scale", "d3_scale"):
            model.set_param(k, v)

    t_final = time.time()
    final_out = model.run(
        p_3d,
        t_3d,
        solar_rad=srad_3d,
        vapor_press=vp_3d,
        wind_speed=ws_3d,
        timestamps=ts_dates,
        return_grids=True,
    )
    sim_cal = final_out["reach_streamflow_m3_s"]
    print(
        f"  • Full 6-year spatial simulation complete in {time.time()-t_final:.2f}s! "
        f"(Cumulative balance error: {final_out['cumulative_balance_error_m3']:.2e} m³)"
    )

    cal_j_cal, cal_scores_cal = score_run(sim_cal, cal_slice)
    cal_j_val, cal_scores_val = score_run(sim_cal, val_slice)
    full_j, full_scores = score_run(sim_cal, full_slice)

    # Strawberry Valley Project transbasin summer irrigation delivery (July-September)
    m_arr = np.array([d.month for d in dates])
    transbasin_m3_s = np.zeros(len(dates))
    transbasin_m3_s[m_arr == 7] = 6.5
    transbasin_m3_s[m_arr == 8] = 5.5
    transbasin_m3_s[m_arr == 9] = 3.5

    sim_spanish_tb = sim_cal[:, 4] + transbasin_m3_s
    sp_tb_cal_kge = calculate_signatures(sim_spanish_tb[cal_slice], q_spanish[cal_slice])["kge"]
    sp_tb_val_kge = calculate_signatures(sim_spanish_tb[val_slice], q_spanish[val_slice])["kge"]
    sp_tb_5y_kge = calculate_signatures(sim_spanish_tb[full_slice], q_spanish[full_slice])["kge"]
    sp_tb_5y_r = calculate_signatures(sim_spanish_tb[full_slice], q_spanish[full_slice])["pearson_r"]

    print("\n" + "=" * 96)
    print("📊 Multi-Gauge Performance Summary:")
    print("=" * 96)
    print(f"{'Gauge / Reach':<35} | {'Calib KGE':<9} | {'Valid KGE':<9} | {'5Y KGE':<8} | {'5Y NSE':<8} | {'5Y r'}")
    print("-" * 96)
    obs_by_reach = {0: q_provo, 2: q_af, 3: q_hobble, 4: q_spanish}
    for idx, name, key in [
        (0, "Upper Provo (Reach 0, 10154200)", "provo_kge"),
        (2, "American Fork (Reach 2, 10164500)", "af_kge"),
        (3, "Hobble Creek (Reach 3, 10153100)", "hobble_kge"),
        (4, "Spanish Fork (Reach 4, Natural)", "spanish_kge"),
    ]:
        s_full = sim_cal[full_slice, idx]
        o_full = obs_by_reach[idx][full_slice]
        sigs_full = calculate_signatures(s_full, o_full)
        print(
            f"{name:<35} | {cal_scores_cal[key]:9.3f} | {cal_scores_val[key]:9.3f} | "
            f"{full_scores[key]:8.3f} | {sigs_full['nse']:8.3f} | {sigs_full['pearson_r']:6.3f}"
        )
    sp_tb_5y_nse = calculate_signatures(sim_spanish_tb[full_slice], q_spanish[full_slice])["nse"]
    print(
        f"{'Spanish Fork (With Transbasin CUP)':<35} | {sp_tb_cal_kge:9.3f} | {sp_tb_val_kge:9.3f} | "
        f"{sp_tb_5y_kge:8.3f} | {sp_tb_5y_nse:8.3f} | {sp_tb_5y_r:6.3f}"
    )
    print("-" * 96)
    print(f"{'Composite Multi-Gauge J':<35} | {cal_j_cal:9.3f} | {cal_j_val:9.3f} | {full_j:8.3f}")
    print("=" * 96)

    # 6. Generate Comprehensive Results Visualization
    print("\n[7] Generating 2D spatial maps and multi-gauge hydrographs...")
    fig = plt.figure(figsize=(18.5, 12.2), facecolor="#ffffff")
    gs = fig.add_gridspec(3, 3, width_ratios=[1.0, 1.0, 1.45], hspace=0.38, wspace=0.34)

    # Spatial Map 1: DEM Elevation & Stream Reaches
    ax_dem = fig.add_subplot(gs[0, 0])
    elev_masked = np.where(mask, elev, np.nan)
    im_dem = ax_dem.imshow(elev_masked, cmap="terrain", extent=[-112.25, -110.85, 39.75, 40.75], vmin=1250, vmax=3500)
    cbar1 = plt.colorbar(im_dem, ax=ax_dem, fraction=0.046, pad=0.04)
    cbar1.set_label("Elevation (m)", fontsize=8.5)
    ax_dem.set_title("1 km DEM & Basin Boundary", fontsize=10.5, fontweight="bold")
    ax_dem.set_xlabel("Longitude (°W)", fontsize=8.5)
    ax_dem.set_ylabel("Latitude (°N)", fontsize=8.5)

    # Spatial Map 2: Peak Snowpack SWE (WY 2023 Record Snow Year)
    ax_swe = fig.add_subplot(gs[0, 1])
    # Peak SWE in WY 2023 (approx April 2023, timestep index ~1650)
    swe_3d = final_out["swe_mm"]
    wy2023_peak_swe = np.nanmax(swe_3d[1461:1826], axis=0)
    im_swe = ax_swe.imshow(wy2023_peak_swe, cmap="Blues", extent=[-112.25, -110.85, 39.75, 40.75])
    cbar2 = plt.colorbar(im_swe, ax=ax_swe, fraction=0.046, pad=0.04)
    cbar2.set_label("Peak SWE (mm)", fontsize=8.5)
    ax_swe.set_title("Peak Snowpack SWE (WY 2023 Flood)", fontsize=10.5, fontweight="bold")
    ax_swe.set_xlabel("Longitude (°W)", fontsize=8.5)

    # Spatial Map 3: Mean Annual Evapotranspiration
    ax_et = fig.add_subplot(gs[1, 0])
    et_3d = final_out["et_mm"]
    mean_annual_et = np.nanmean(et_3d[365:], axis=0) * 365.25
    im_et = ax_et.imshow(mean_annual_et, cmap="YlGn", extent=[-112.25, -110.85, 39.75, 40.75])
    cbar3 = plt.colorbar(im_et, ax=ax_et, fraction=0.046, pad=0.04)
    cbar3.set_label("Mean ET (mm/yr)", fontsize=8.5)
    ax_et.set_title("Mean Annual ET (VIC Model)", fontsize=10.5, fontweight="bold")
    ax_et.set_xlabel("Longitude (°W)", fontsize=8.5)
    ax_et.set_ylabel("Latitude (°N)", fontsize=8.5)

    # Spatial Map 4: Mean Root-Zone Soil Moisture
    ax_sm = fig.add_subplot(gs[1, 1])
    sm_3d = final_out["soil_moisture"]
    mean_sm = np.nanmean(sm_3d[365:], axis=0)
    im_sm = ax_sm.imshow(mean_sm, cmap="cividis", extent=[-112.25, -110.85, 39.75, 40.75])
    cbar4 = plt.colorbar(im_sm, ax=ax_sm, fraction=0.046, pad=0.04)
    cbar4.set_label("Soil Moisture Fraction", fontsize=8.5)
    ax_sm.set_title("Mean Root-Zone Soil Moisture", fontsize=10.5, fontweight="bold")
    ax_sm.set_xlabel("Longitude (°W)", fontsize=8.5)

    # Left Bottom: Basin Summary Scorecard Box
    ax_box = fig.add_subplot(gs[2, :2])
    ax_box.axis("off")
    scorecard_text = (
        f"UTAH, PROVO & SPANISH FORK 1 KM VIC MODEL SUMMARY:\n"
        f"--------------------------------------------------------------------------------\n"
        f"• Grid:            111 x 120 (1 km), 7,258 active cells (~7,258 km²)\n"
        f"• Physics:         VIC-3L (b_scale={best_params['b_scale']:.2f}), Temp-Index Snow,\n"
        f"                   FAO-56 Penman-Monteith ET, ARNO Baseflow (d1={best_params['arno_d1']:.1f}, d2={best_params['arno_d2']:.2f})\n"
        f"• Management:      Pacificorp flume (AF); Strawberry CUP import (Spanish Fork)\n"
        f"• Upper Provo:     Val KGE={cal_scores_val['provo_kge']:.3f} | 5Y KGE={full_scores['provo_kge']:.3f}, NSE={calculate_signatures(sim_cal[full_slice, 0], q_provo[full_slice])['nse']:.3f} (r={calculate_signatures(sim_cal[full_slice, 0], q_provo[full_slice])['pearson_r']:.3f})\n"
        f"• American Fork:   Val KGE={cal_scores_val['af_kge']:.3f} | 5Y KGE={full_scores['af_kge']:.3f}, NSE={calculate_signatures(sim_cal[full_slice, 2], q_af[full_slice])['nse']:.3f} (r={calculate_signatures(sim_cal[full_slice, 2], q_af[full_slice])['pearson_r']:.3f})\n"
        f"• Hobble Creek:    Val KGE={cal_scores_val['hobble_kge']:.3f} | 5Y KGE={full_scores['hobble_kge']:.3f}, NSE={calculate_signatures(sim_cal[full_slice, 3], q_hobble[full_slice])['nse']:.3f} (r={calculate_signatures(sim_cal[full_slice, 3], q_hobble[full_slice])['pearson_r']:.3f})\n"
        f"• Spanish Fork:    Natural KGE={full_scores['spanish_kge']:.3f} | Regulated KGE={sp_tb_5y_kge:.3f} (r={sp_tb_5y_r:.3f})\n"
        f"• Composite J:     Calib={cal_j_cal:.3f} | Out-of-Sample Valid={cal_j_val:.3f} | 5Y={full_j:.3f}"
    )
    ax_box.text(0.01, 0.94, scorecard_text, transform=ax_box.transAxes, fontsize=8.3, verticalalignment="top", fontfamily="monospace",
                bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8fafc", edgecolor="#94a3b8", alpha=0.95))

    # Right Column: Hydrographs for the 3 Major Natural Headwater Gauges
    # Hydrograph 1: Upper Provo River (USGS 10154200)
    ax_q1 = fig.add_subplot(gs[0, 2])
    eval_dates = dates[365:]
    ax_q1.plot(eval_dates, q_provo[365:], color="#1e293b", lw=1.5, label="Observed (USGS 10154200)")
    ax_q1.plot(eval_dates, sim_cal[365:, 0], color="#2563eb", lw=1.5, label="Simulated (drip 1km VIC)")
    ax_q1.axvline(dates[1461], color="#94a3b8", linestyle="--", lw=1.2)
    ax_q1.set_ylabel("Q (m³/s)", fontsize=8.5, fontweight="bold")
    r0 = calculate_signatures(sim_cal[full_slice, 0], q_provo[full_slice])["pearson_r"]
    ax_q1.set_title(f"Upper Provo River (Reach 0) — Valid KGE={cal_scores_val['provo_kge']:.3f} | 5Y KGE={full_scores['provo_kge']:.3f} (r={r0:.3f})", fontsize=9.5, fontweight="bold")
    ax_q1.legend(loc="upper right", fontsize=7.5, frameon=True)
    ax_q1.grid(True, linestyle="--", alpha=0.4)

    # Hydrograph 2: American Fork (USGS 10164500)
    ax_q2 = fig.add_subplot(gs[1, 2], sharex=ax_q1)
    ax_q2.plot(eval_dates, q_af[365:], color="#1e293b", lw=1.5, label="Observed (USGS 10164500)")
    ax_q2.plot(eval_dates, sim_cal[365:, 2], color="#059669", lw=1.5, label="Simulated (drip 1km VIC)")
    ax_q2.axvline(dates[1461], color="#94a3b8", linestyle="--", lw=1.2)
    ax_q2.set_ylabel("Q (m³/s)", fontsize=8.5, fontweight="bold")
    r2 = calculate_signatures(sim_cal[full_slice, 2], q_af[full_slice])["pearson_r"]
    ax_q2.set_title(f"American Fork ab Powerplant (Reach 2) — Valid KGE={cal_scores_val['af_kge']:.3f} | 5Y KGE={full_scores['af_kge']:.3f} (r={r2:.3f})", fontsize=9.5, fontweight="bold")
    ax_q2.legend(loc="upper right", fontsize=7.5, frameon=True)
    ax_q2.grid(True, linestyle="--", alpha=0.4)

    # Hydrograph 3: Spanish Fork at Castilla (USGS 10150500)
    ax_q3 = fig.add_subplot(gs[2, 2], sharex=ax_q1)
    ax_q3.plot(eval_dates, q_spanish[365:], color="#1e293b", lw=1.5, label="Observed Regulated (USGS 10150500)")
    ax_q3.plot(eval_dates, sim_spanish_tb[365:], color="#e11d48", lw=1.5, label="Simulated Regulated (drip 1km VIC)")
    ax_q3.fill_between(eval_dates, q_spanish[365:], sim_spanish_tb[365:], color="#fca5a5", alpha=0.20)
    ax_q3.axvline(dates[1461], color="#94a3b8", linestyle="--", lw=1.2)
    ax_q3.text(dates[913], ax_q3.get_ylim()[1]*0.84, "Calib Period", ha="center", fontsize=8, color="#64748b", fontweight="bold")
    ax_q3.text(dates[1880], ax_q3.get_ylim()[1]*0.60, "Valid (2023 Flood)", ha="center", fontsize=8, color="#64748b", fontweight="bold")
    ax_q3.set_ylabel("Q (m³/s)", fontsize=8.5, fontweight="bold")
    ax_q3.set_xlabel("Date (WY 2020 - 2024)", fontsize=9, fontweight="bold")
    ax_q3.set_title(f"Spanish Fork at Castilla (Reach 4) — Regulated Flow (Valid KGE={sp_tb_val_kge:.3f} | 5Y KGE={sp_tb_5y_kge:.3f}, r={sp_tb_5y_r:.3f})", fontsize=9.5, fontweight="bold")
    ax_q3.legend(loc="upper right", fontsize=7.5, frameon=True)
    ax_q3.grid(True, linestyle="--", alpha=0.4)

    ax_q3.xaxis.set_major_locator(mdates.YearLocator())
    ax_q3.xaxis.set_major_formatter(mdates.DateFormatter("Oct %Y"))

    fig.suptitle("Utah, Provo, and Spanish Fork Basin: 1 km 2D Gridded VIC Model Calibration (WY 2020-2024)",
                 fontsize=14, fontweight="bold", color="#0f172a", y=0.98)

    out_fig = "examples/utah_basin_vic_1km_results.png"
    plt.savefig(out_fig, dpi=200, bbox_inches="tight")
    print(f"\n📊 Comprehensive results visualization saved to: {out_fig}")


if __name__ == "__main__":
    main()

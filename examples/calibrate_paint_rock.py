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

"""Run an enhanced calibration loop for Paint Rock River (USGS 03574500) using drip.ai.calibrate."""

import time
import numpy as np
import drip
from drip.ai import design_model, calibrate, calculate_signatures
from paint_rock_river import fetch_openmeteo_weather, fetch_usgs_flow


def main():
    print("=" * 70)
    print("🎯 drip: Enhanced Paint Rock River Calibration (USGS 03574500)")
    print("=" * 70)

    # 1. Setup model with karst physics
    config, rationale = design_model(
        "Karst limestone Cumberland Plateau river basin in North Alabama with "
        "dense deciduous forest, alluvial valley, and gaining/losing stream reaches."
    )
    print(f"[1] Physics Configuration:\n    {rationale}\n")

    # 2. Fetch data (Spring 2023: Jan - Jun)
    start_date = "2023-01-01"
    end_date = "2023-06-30"
    lat, lon = 34.624, -86.306
    basin_area_km2 = 1088.0

    print(f"[2] Fetching USGS observations and weather ({start_date} to {end_date})...")
    obs_flow_dict = fetch_usgs_flow("03574500", start_date, end_date)
    weather = fetch_openmeteo_weather(lat, lon, start_date, end_date)

    dates = weather["time"]
    precip_mm = np.array(weather["precipitation_sum"], dtype=np.float64)
    temp_c = np.array(weather["temperature_2m_mean"], dtype=np.float64)
    solar_rad_w_m2 = np.array(weather["shortwave_radiation_sum"], dtype=np.float64) * 1e6 / 86400.0
    observed_flow = np.array([obs_flow_dict.get(d, np.nan) for d in dates])

    # 3. Configure physical basin geometry in model
    model = drip.Model(config)
    model.set_param("area_m2", basin_area_km2 * 1e6)
    model.set_param("reach_length_m", 65000.0)
    model.set_param("reach_width_m", 35.0)
    model.set_param("reach_slope", 0.0008)

    # Baseline uncalibrated run
    uncal_res = model.run(precip_mm, temp_c, solar_rad=solar_rad_w_m2)
    uncal_flow = uncal_res["streamflow_m3_s"]
    base_metrics = calculate_signatures(uncal_flow, observed_flow)

    print(f"\n[3] Baseline (Uncalibrated) Metrics:")
    print(f"    KGE:       {base_metrics['kge']:.3f}")
    print(f"    NSE:       {base_metrics['nse']:.3f}")
    print(f"    Pearson r: {base_metrics['pearson_r']:.3f}")
    print(f"    PBIAS:     {base_metrics['pbias_percent']:.1f}%")

    # 4. Run DDS calibration loop with expanded physical bounds
    print("\n[4] Starting Dynamically Dimensioned Search (DDS) calibration loop...")
    print("    Optimizing canopy interception, variable infiltration, karst storage, and bed conductance...")

    param_bounds = {
        "canopy_max_storage_mm": (2.0, 12.0),
        "vic_b_infilt": (0.05, 0.70),
        "arno_d1": (0.5, 15.0),
        "arno_d2": (0.20, 0.95),
        "baseflow_k": (0.001, 0.08),
        "karst_conduit_k": (0.05, 0.60),
        "karst_exchange_k": (0.005, 0.35),
        "linear_interflow_k": (0.001, 0.15),
        "bed_conductance_m2_s": (0.001, 0.10),
        "initial_gw_storage_mm": (0.1, 40.0),
    }

    t0 = time.time()
    best_params, eval_results = calibrate(
        model=model,
        precip_mm=precip_mm,
        temp_c=temp_c,
        observed_flow=observed_flow,
        solar_rad=solar_rad_w_m2,
        parameter_bounds=param_bounds,
        max_evals=600,
        metric="kge",
        area_scale=1.0,
        seed=777,
    )
    elapsed = time.time() - t0

    cal_metrics = eval_results["metrics"]

    print(f"\n[5] Calibration Complete in {elapsed:.2f} seconds (600 model evaluations)!")
    print(f"    Speed: {(elapsed / 600) * 1000:.2f} ms / complete multi-month simulation")

    print("\n[6] Calibrated Parameters:")
    for k, v in best_params.items():
        print(f"    • {k:25s} = {v:8.4f}")

    print("\n[7] Metric Comparison:")
    print(f"    Metric            | Baseline | Calibrated | Improvement")
    print(f"    ------------------+----------+------------+------------")
    print(f"    Kling-Gupta (KGE) | {base_metrics['kge']:8.3f} | {cal_metrics['kge']:10.3f} | {cal_metrics['kge'] - base_metrics['kge']:+11.3f}")
    print(f"    Nash-Sutcliffe    | {base_metrics['nse']:8.3f} | {cal_metrics['nse']:10.3f} | {cal_metrics['nse'] - base_metrics['nse']:+11.3f}")
    print(f"    Pearson r         | {base_metrics['pearson_r']:8.3f} | {cal_metrics['pearson_r']:10.3f} | {cal_metrics['pearson_r'] - base_metrics['pearson_r']:+11.3f}")
    print(f"    Percent Bias (PBIAS)| {base_metrics['pbias_percent']:7.1f}% | {cal_metrics['pbias_percent']:9.1f}% | {abs(base_metrics['pbias_percent']) - abs(cal_metrics['pbias_percent']):+10.1f}% reduction")
    print(f"    RMSE (m³/s)       | {base_metrics['rmse']:8.2f} | {cal_metrics['rmse']:10.2f} | {base_metrics['rmse'] - cal_metrics['rmse']:+11.2f} m³/s")

    print("\n[8] Calibrated Hydrograph Preview (Flood Event Late January 2023):")
    cal_flow = eval_results["simulated_flow"]
    print("    Date       | Precip (mm) | Obs Flow (m³/s) | Calibrated Sim (m³/s)")
    print("    " + "-" * 62)
    for i in range(20, 31):
        d = dates[i]
        p = precip_mm[i]
        obs = observed_flow[i]
        sim = cal_flow[i]
        print(f"    {d} | {p:11.1f} | {obs:15.2f} | {sim:21.2f}")


if __name__ == "__main__":
    main()

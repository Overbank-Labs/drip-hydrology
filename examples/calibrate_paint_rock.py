#!/usr/bin/env python3
"""Run a calibration loop for Paint Rock River (USGS 03574500) using drip.ai.calibrate."""

import time
import numpy as np
import drip
from drip.ai import design_model, calibrate
from paint_rock_river import fetch_openmeteo_weather, fetch_usgs_flow


def main():
    print("=" * 70)
    print("🎯 drip: Paint Rock River Model Calibration (USGS 03574500)")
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

    # 3. Baseline uncalibrated run
    model = drip.Model(config)
    uncal_res = model.run(precip_mm, temp_c, solar_rad=solar_rad_w_m2)
    uncal_flow = uncal_res["streamflow_m3_s"] * basin_area_km2
    from drip.ai import calculate_signatures
    base_metrics = calculate_signatures(uncal_flow, observed_flow)

    print(f"\n[3] Baseline (Uncalibrated) Metrics:")
    print(f"    KGE:   {base_metrics['kge']:.3f}")
    print(f"    NSE:   {base_metrics['nse']:.3f}")
    print(f"    PBIAS: {base_metrics['pbias_percent']:.1f}%")

    # 4. Run DDS calibration loop
    print("\n[4] Starting Dynamically Dimensioned Search (DDS) calibration loop...")
    print("    Tuning canopy storage, infiltration b, baseflow retention, and karst conduit/matrix exchange...")

    param_bounds = {
        "canopy_max_storage_mm": (2.0, 10.0),
        "vic_b_infilt": (0.01, 0.50),
        "linear_interflow_k": (0.001, 0.10),
        "arno_d1": (1.0, 25.0),
        "arno_d2": (0.20, 0.90),
        "baseflow_k": (0.001, 0.05),
        "karst_conduit_k": (0.01, 0.30),
        "karst_exchange_k": (0.001, 0.15),
    }

    t0 = time.time()
    best_params, eval_results = calibrate(
        model=model,
        precip_mm=precip_mm,
        temp_c=temp_c,
        observed_flow=observed_flow,
        solar_rad=solar_rad_w_m2,
        parameter_bounds=param_bounds,
        max_evals=200,
        metric="kge",
        area_scale=basin_area_km2,
        seed=100,
    )
    elapsed = time.time() - t0

    cal_metrics = eval_results["metrics"]

    print(f"\n[5] Calibration Complete in {elapsed:.2f} seconds (200 model evaluations)!")
    print(f"    Average evaluation time: {(elapsed / 200) * 1000:.2f} ms / run")

    print("\n[6] Calibrated Parameters:")
    for k, v in best_params.items():
        print(f"    • {k:25s} = {v:8.4f}")

    print("\n[7] Metric Improvement:")
    print(f"    Metric   | Baseline | Calibrated | Improvement")
    print(f"    ---------+----------+------------+------------")
    print(f"    KGE      | {base_metrics['kge']:8.3f} | {cal_metrics['kge']:10.3f} | {cal_metrics['kge'] - base_metrics['kge']:+11.3f}")
    print(f"    NSE      | {base_metrics['nse']:8.3f} | {cal_metrics['nse']:10.3f} | {cal_metrics['nse'] - base_metrics['nse']:+11.3f}")
    print(f"    PBIAS    | {base_metrics['pbias_percent']:7.1f}% | {cal_metrics['pbias_percent']:9.1f}% | {abs(base_metrics['pbias_percent']) - abs(cal_metrics['pbias_percent']):+10.1f}% reduction")
    print(f"    Pearson r| {base_metrics['pearson_r']:8.3f} | {cal_metrics['pearson_r']:10.3f} | {cal_metrics['pearson_r'] - base_metrics['pearson_r']:+11.3f}")

    print("\n[8] Calibrated Hydrograph Preview:")
    cal_flow = eval_results["simulated_flow"]
    print("    Date       | Precip (mm) | Obs Flow (m³/s) | Calibrated Sim (m³/s)")
    print("    " + "-" * 62)
    for i in range(20, 30):
        d = dates[i]
        p = precip_mm[i]
        obs = observed_flow[i]
        sim = cal_flow[i]
        print(f"    {d} | {p:11.1f} | {obs:15.2f} | {sim:21.2f}")


if __name__ == "__main__":
    main()

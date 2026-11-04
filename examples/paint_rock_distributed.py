#!/usr/bin/env python3
"""Distributed Hydrological Simulation of the Paint Rock River Basin with DAG Channel Routing.

Discretizes Paint Rock River into 5 sub-basins / elevation zones:
1. Larkin Fork (260 km²)
2. Estill Fork (220 km²)
3. Hurricane Creek (200 km²)
4. Upper Paint Rock Valley (240 km²)
5. Lower Paint Rock at Woodville (168 km²; USGS 03574500 Outlet)
"""

import sys
sys.path.append("examples")
import numpy as np
import drip
from drip.ai import calculate_signatures
from paint_rock_river import fetch_openmeteo_weather, fetch_usgs_flow


def main():
    print("=" * 75)
    print("🌊 drip: Distributed Hydrological Model for Paint Rock River Basin")
    print("USGS Gauge: 03574500 (Paint Rock River near Woodville, AL)")
    print("=" * 75)

    # 1. Physics configuration: Karst dual-porosity + Muskingum-Cunge routing
    config = drip.ModelConfig(
        snow="temp_index",
        canopy="bucket",
        infiltration="vic_variable_infiltration",
        percolation="brooks_corey",
        baseflow="arno",
        groundwater="karst_dual_porosity",
        stream_aquifer="riverbed_conductance",
        routing="muskingum_cunge",
        dt_seconds=86400.0,
    )

    # 2. Define Distributed Sub-basins / HRUs
    subbasins = [
        {"name": "Larkin Fork", "area_km2": 260.0, "reach_idx": 0},
        {"name": "Estill Fork", "area_km2": 220.0, "reach_idx": 1},
        {"name": "Hurricane Creek", "area_km2": 200.0, "reach_idx": 2},
        {"name": "Upper Paint Rock Valley", "area_km2": 240.0, "reach_idx": 3},
        {"name": "Lower Paint Rock (Woodville)", "area_km2": 168.0, "reach_idx": 4},
    ]

    total_area_km2 = sum(s["area_km2"] for s in subbasins)
    print(f"\n[1] Discretized {len(subbasins)} Sub-basins (Total Area: {total_area_km2:.1f} km²):")
    for s in subbasins:
        print(f"    • {s['name']:30s} Area: {s['area_km2']:5.1f} km² -> Drains into Reach {s['reach_idx']}")

    # 3. Define River Reach Network DAG (Topological Connectivity)
    # Headwaters (0, 1, 2) converge at Princeton into Upper Main Stem (3), which drains to Outlet (4)
    reaches = [
        {"reach_idx": 0, "name": "Larkin Fork Reach", "downstream": 3, "length_km": 28.0, "width_m": 18.0, "slope": 0.0022},
        {"reach_idx": 1, "name": "Estill Fork Reach", "downstream": 3, "length_km": 24.0, "width_m": 16.0, "slope": 0.0025},
        {"reach_idx": 2, "name": "Hurricane Creek Reach", "downstream": 3, "length_km": 22.0, "width_m": 14.0, "slope": 0.0032},
        {"reach_idx": 3, "name": "Upper Main Stem Reach", "downstream": 4, "length_km": 32.0, "width_m": 32.0, "slope": 0.0011},
        {"reach_idx": 4, "name": "Lower Main Stem (Woodville Outlet)", "downstream": None, "length_km": 26.0, "width_m": 42.0, "slope": 0.0006},
    ]

    print(f"\n[2] River Reach Network DAG (Level-set Scheduled):")
    for r in reaches:
        dest = f"Reach {r['downstream']}" if r['downstream'] is not None else "BASIN OUTLET"
        print(f"    • Reach {r['reach_idx']} ({r['name']}) -> {dest} | L={r['length_km']}km, W={r['width_m']}m, S={r['slope']}")

    # 4. Define Lateral Subsurface / Karst Aquifer Connections
    lateral_connections = [
        {"from": 0, "to": 3, "distance_m": 4000.0, "width_m": 1500.0, "transmissivity_m2_s": 0.04},
        {"from": 1, "to": 3, "distance_m": 3500.0, "width_m": 1200.0, "transmissivity_m2_s": 0.04},
        {"from": 2, "to": 3, "distance_m": 3000.0, "width_m": 1000.0, "transmissivity_m2_s": 0.03},
        {"from": 3, "to": 4, "distance_m": 6000.0, "width_m": 2500.0, "transmissivity_m2_s": 0.06},
    ]

    # 5. Calibrated Multi-Subbasin Karst Parameters
    calibrated_params = {
        # Baseline basin-wide parameters
        "canopy_max_storage_mm": 11.90,
        "vic_b_infilt": 0.265,
        "arno_d1": 0.63,
        "arno_d2": 0.94,
        "baseflow_k": 0.080,
        "karst_conduit_k": 0.593,
        "karst_exchange_k": 0.349,
        "linear_interflow_k": 0.148,
        "bed_conductance_m2_s": 0.0023,
        "initial_gw_storage_mm": 0.0584,
        # Optimal Sub-basin Specific Overrides from Multi-Subbasin Calibration
        "canopy_max_storage_mm_0": 14.37,
        "vic_b_infilt_0": 0.499,
        "karst_conduit_k_0": 0.844,
        "canopy_max_storage_mm_1": 14.52,
        "vic_b_infilt_1": 0.499,
        "karst_conduit_k_1": 0.850,
        "canopy_max_storage_mm_2": 14.35,
        "vic_b_infilt_2": 0.496,
        "karst_conduit_k_2": 0.847,
        "canopy_max_storage_mm_3": 14.97,
        "vic_b_infilt_3": 0.110,
        "arno_d1_3": 0.200,
        "karst_conduit_k_3": 0.848,
        "bed_conductance_m2_s_3": 0.0038,
        "canopy_max_storage_mm_4": 14.90,
        "vic_b_infilt_4": 0.104,
        "arno_d1_4": 0.212,
        "karst_conduit_k_4": 0.848,
        "bed_conductance_m2_s_4": 0.0012,
    }

    # 6. Build Distributed Model
    model = drip.create_distributed_model(
        config=config,
        subbasins=subbasins,
        reaches=reaches,
        lateral_connections=lateral_connections,
        params=calibrated_params,
    )

    # 7. Fetch data (Spring 2023)
    start_date = "2023-01-01"
    end_date = "2023-06-30"
    lat, lon = 34.624, -86.306

    print(f"\n[3] Fetching Forcings and USGS Observations ({start_date} to {end_date})...")
    obs_flow_dict = fetch_usgs_flow("03574500", start_date, end_date)
    weather = fetch_openmeteo_weather(lat, lon, start_date, end_date)

    dates = weather["time"]
    precip_mm = np.array(weather["precipitation_sum"], dtype=np.float64)
    temp_c = np.array(weather["temperature_2m_mean"], dtype=np.float64)
    solar_rad_w_m2 = np.array(weather["shortwave_radiation_sum"], dtype=np.float64) * 1e6 / 86400.0
    observed_flow = np.array([obs_flow_dict.get(d, np.nan) for d in dates])

    # 8. Run Distributed Model (Rust parallel level-set DAG routing)
    print("\n[4] Running Multi-Reach Distributed Simulation in Rust...")
    results = model.run(precip_mm, temp_c, solar_rad=solar_rad_w_m2)

    reach_q = results["reach_streamflow_m3_s"]  # Shape [181, 5]
    outlet_q = results["streamflow_m3_s"]       # Outlet at Reach 4
    balance_error = results["cumulative_balance_error_m3"]

    print(f"    Simulation complete.")
    print(f"    Domain mass balance error: {balance_error:.6f} m³")

    # 9. Evaluate Performance at Outlet Gauge
    metrics = calculate_signatures(outlet_q, observed_flow)
    print(f"\n[5] Model Performance at Woodville Gauge (USGS 03574500):")
    print(f"    Kling-Gupta Efficiency (KGE): {metrics['kge']:.3f}")
    print(f"    Nash-Sutcliffe Efficiency (NSE): {metrics['nse']:.3f}")
    print(f"    Pearson Correlation (r):       {metrics['pearson_r']:.3f}")
    print(f"    Percent Bias (PBIAS):          {metrics['pbias_percent']:.1f}%")
    print(f"    Mean Observed Flow:            {np.nanmean(observed_flow):.2f} m³/s")
    print(f"    Mean Simulated Outlet Flow:    {np.mean(outlet_q):.2f} m³/s")

    # 10. Tributary Streamflow Contributions across DAG
    print("\n[6] Distributed Tributary Streamflow Breakdown (Mean Discharge):")
    tributary_means = np.mean(reach_q, axis=0)
    for i, r in enumerate(reaches):
        pct = (tributary_means[i] / np.mean(outlet_q)) * 100.0
        print(f"    • Reach {i:1d} ({r['name']:30s}): {tributary_means[i]:6.2f} m³/s ({pct:5.1f}% of basin total)")

    print("\n[7] Sample Storm Hydrograph Across Reaches (Jan 24 - 28, 2023 Flood):")
    print("    Date       | Rain (mm) | Larkin Fork | Estill Fork | Hurricane | Upper Main | Woodville Outlet (Obs)")
    print("    " + "-" * 98)
    for t in range(23, 29):
        d = dates[t]
        p = precip_mm[t]
        q_larkin = reach_q[t, 0]
        q_estill = reach_q[t, 1]
        q_hurr = reach_q[t, 2]
        q_upper = reach_q[t, 3]
        q_out = reach_q[t, 4]
        obs = observed_flow[t]
        print(f"    {d} | {p:9.1f} | {q_larkin:11.2f} | {q_estill:11.2f} | {q_hurr:9.2f} | {q_upper:10.2f} | {q_out:11.2f} ({obs:.2f})")


if __name__ == "__main__":
    main()

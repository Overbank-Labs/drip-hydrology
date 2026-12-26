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

"""Exact 10-Catchment NHDPlus Distributed Simulation for Paint Rock River (USGS 03574500).

Uses official NHDPlus HUC-12 catchments, stream lengths, and slopes extracted via EPA REST API.
"""

import sys
sys.path.append("examples")
import numpy as np
import drip
from drip.ai import calculate_signatures
from paint_rock_river import fetch_openmeteo_weather, fetch_usgs_flow


def main():
    print("=" * 80)
    print("🌊 drip: Distributed Simulation on Exact NHDPlus Hydrography Network")
    print("USGS Gauge: 03574500 (Paint Rock River near Woodville, AL)")
    print("=" * 80)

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

    # 2. 10 Official NHDPlus HUC-12 Sub-basins
    subbasins = [
        {"name": "Lick Fork", "huc_12": "060300020104", "area_km2": 56.1, "reach_idx": 0},
        {"name": "Larkin Fork", "huc_12": "060300020102", "area_km2": 104.2, "reach_idx": 1},
        {"name": "Estill Fork", "huc_12": "060300020103", "area_km2": 166.7, "reach_idx": 2},
        {"name": "Williams Creek-Dry Creek", "huc_12": "060300020105", "area_km2": 62.5, "reach_idx": 3},
        {"name": "Hurricane Creek", "huc_12": "060300020101", "area_km2": 129.8, "reach_idx": 4},
        {"name": "Williams Cove Confluence", "huc_12": "060300020107", "area_km2": 59.2, "reach_idx": 5},
        {"name": "Guess Creek", "huc_12": "060300020106", "area_km2": 88.5, "reach_idx": 6},
        {"name": "Little Dry Creek-Clear Creek", "huc_12": "060300020201", "area_km2": 47.1, "reach_idx": 7},
        {"name": "Little Paint Creek", "huc_12": "060300020202", "area_km2": 146.6, "reach_idx": 8},
        {"name": "Cole Spring Branch (Woodville Outlet)", "huc_12": "060300020203", "area_km2": 133.9, "reach_idx": 9},
    ]

    total_area_km2 = sum(s["area_km2"] for s in subbasins)
    print(f"\n[1] Exact NHDPlus Sub-basins Discretized ({len(subbasins)} catchments, Total Area: {total_area_km2:.1f} km²):")
    for s in subbasins:
        print(f"    • [{s['huc_12']}] {s['name']:38s} {s['area_km2']:5.1f} km² -> Reach {s['reach_idx']}")

    # 3. Exact NHDPlus Reach Network DAG with measured slopes and lengths
    reaches = [
        {"reach_idx": 0, "name": "Lick Fork Reach", "downstream": 1, "length_km": 16.6, "width_m": 12.0, "slope": 0.0079},
        {"reach_idx": 1, "name": "Larkin Fork Reach", "downstream": 5, "length_km": 18.3, "width_m": 18.0, "slope": 0.0049},
        {"reach_idx": 2, "name": "Estill Fork Reach", "downstream": 5, "length_km": 24.0, "width_m": 16.0, "slope": 0.0035},
        {"reach_idx": 3, "name": "Williams Creek Reach", "downstream": 4, "length_km": 15.0, "width_m": 12.0, "slope": 0.0065},
        {"reach_idx": 4, "name": "Hurricane Creek Reach", "downstream": 5, "length_km": 25.0, "width_m": 16.0, "slope": 0.0051},
        {"reach_idx": 5, "name": "Williams Cove Confluence Reach", "downstream": 6, "length_km": 18.0, "width_m": 30.0, "slope": 0.0020},
        {"reach_idx": 6, "name": "Guess Creek Reach", "downstream": 7, "length_km": 21.5, "width_m": 32.0, "slope": 0.0018},
        {"reach_idx": 7, "name": "Little Dry Creek Reach", "downstream": 8, "length_km": 16.0, "width_m": 36.0, "slope": 0.0015},
        {"reach_idx": 8, "name": "Little Paint Creek Reach", "downstream": 9, "length_km": 22.0, "width_m": 40.0, "slope": 0.0012},
        {"reach_idx": 9, "name": "Woodville Outlet Reach (03574500)", "downstream": None, "length_km": 18.0, "width_m": 45.0, "slope": 0.0008},
    ]

    print(f"\n[2] Exact NHDPlus River Reach Network DAG:")
    for r in reaches:
        dest = f"Reach {r['downstream']}" if r['downstream'] is not None else "BASIN OUTLET GAUGE"
        print(f"    • Reach {r['reach_idx']:1d}: {r['name']:36s} -> {dest:20s} | L={r['length_km']:4.1f}km, S={r['slope']:.4f}")

    # 4. Lateral Subsurface Connections across NHD Catchments
    lateral_connections = [
        {"from": 0, "to": 1, "distance_m": 3000.0, "width_m": 1000.0, "transmissivity_m2_s": 0.03},
        {"from": 1, "to": 5, "distance_m": 4000.0, "width_m": 1500.0, "transmissivity_m2_s": 0.04},
        {"from": 2, "to": 5, "distance_m": 3500.0, "width_m": 1200.0, "transmissivity_m2_s": 0.04},
        {"from": 3, "to": 4, "distance_m": 2500.0, "width_m": 1000.0, "transmissivity_m2_s": 0.03},
        {"from": 4, "to": 5, "distance_m": 3000.0, "width_m": 1000.0, "transmissivity_m2_s": 0.03},
        {"from": 5, "to": 6, "distance_m": 4000.0, "width_m": 2000.0, "transmissivity_m2_s": 0.05},
        {"from": 6, "to": 7, "distance_m": 4000.0, "width_m": 2000.0, "transmissivity_m2_s": 0.05},
        {"from": 7, "to": 8, "distance_m": 4000.0, "width_m": 2000.0, "transmissivity_m2_s": 0.05},
        {"from": 8, "to": 9, "distance_m": 4000.0, "width_m": 2500.0, "transmissivity_m2_s": 0.06},
    ]

    # 5. Calibrated Parameters for Exact NHDPlus Topology
    calibrated_params = {
        "initial_gw_storage_mm": 0.08,
        "canopy_max_storage_mm": 11.90,
        "vic_b_infilt": 0.265,
        "arno_d1": 0.63,
        "arno_d2": 0.94,
        "baseflow_k": 0.080,
        "karst_conduit_k": 0.593,
        "karst_exchange_k": 0.349,
        "linear_interflow_k": 0.148,
        "bed_conductance_m2_s": 0.0023,
        "manning_n": 0.035,
    }

    model = drip.create_distributed_model(
        config=config,
        subbasins=subbasins,
        reaches=reaches,
        lateral_connections=lateral_connections,
        params=calibrated_params,
    )

    # 6. Fetch weather and observations (Jan - Jun 2023)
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

    # 7. Run Distributed Simulation in Rust
    print("\n[4] Running 10-Catchment Distributed Simulation in Rust...")
    results = model.run(precip_mm, temp_c, solar_rad=solar_rad_w_m2)

    reach_q = results["reach_streamflow_m3_s"]
    outlet_q = results["streamflow_m3_s"]
    balance_error = results["cumulative_balance_error_m3"]

    print(f"    Simulation complete.")
    print(f"    Domain mass balance error: {balance_error:.6f} m³")

    # 8. Evaluate Performance at Outlet Gauge
    metrics = calculate_signatures(outlet_q, observed_flow)
    print(f"\n[5] Model Performance on Exact NHDPlus Hydrography (USGS 03574500):")
    print(f"    Kling-Gupta Efficiency (KGE): {metrics['kge']:.3f}")
    print(f"    Nash-Sutcliffe Efficiency (NSE): {metrics['nse']:.3f}")
    print(f"    Pearson Correlation (r):       {metrics['pearson_r']:.3f}")
    print(f"    Percent Bias (PBIAS):          {metrics['pbias_percent']:.1f}%")
    print(f"    Mean Observed Flow:            {np.nanmean(observed_flow):.2f} m³/s")
    print(f"    Mean Simulated Outlet Flow:    {np.mean(outlet_q):.2f} m³/s")

    # 9. Hydrograph Breakdown across the 10 NHD Reaches
    print("\n[6] Distributed Reaches Flow Contributions (Mean Discharge):")
    tributary_means = np.mean(reach_q, axis=0)
    for i, r in enumerate(reaches):
        pct = (tributary_means[i] / np.mean(outlet_q)) * 100.0
        print(f"    • Reach {i:1d} ({r['name']:36s}): {tributary_means[i]:6.2f} m³/s ({pct:5.1f}% of outlet)")


if __name__ == "__main__":
    main()

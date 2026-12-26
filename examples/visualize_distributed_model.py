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

"""Generate a comprehensive visualization for the Paint Rock River distributed model:
1. Spatial Map & DAG Network of the 5 sub-basins, stream reaches, and USGS 03574500 gauge.
2. Multi-reach hydrograph comparing observed USGS streamflow against simulated tributary and outlet flows.
"""

import sys
sys.path.append("examples")
from datetime import datetime
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Polygon
import matplotlib.patches as mpatches

import drip
from drip.ai import calculate_signatures
from paint_rock_river import fetch_openmeteo_weather, fetch_usgs_flow


def main():
    print("Generating distributed model visualization for Paint Rock River...")

    # 1. Fetch data
    start_date = "2023-01-01"
    end_date = "2023-06-30"
    lat, lon = 34.624, -86.306

    obs_flow_dict = fetch_usgs_flow("03574500", start_date, end_date)
    weather = fetch_openmeteo_weather(lat, lon, start_date, end_date)

    date_strings = weather["time"]
    dates = [datetime.strptime(d, "%Y-%m-%d") for d in date_strings]
    precip_mm = np.array(weather["precipitation_sum"], dtype=np.float64)
    temp_c = np.array(weather["temperature_2m_mean"], dtype=np.float64)
    solar_rad_w_m2 = np.array(weather["shortwave_radiation_sum"], dtype=np.float64) * 1e6 / 86400.0
    observed_flow = np.array([obs_flow_dict.get(d, np.nan) for d in date_strings])

    # 2. Define distributed model setup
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

    subbasins = [
        {"name": "Lick Fork", "area_km2": 56.1, "reach_idx": 0},
        {"name": "Larkin Fork", "area_km2": 104.2, "reach_idx": 1},
        {"name": "Estill Fork", "area_km2": 166.7, "reach_idx": 2},
        {"name": "Williams Creek-Dry Creek", "area_km2": 62.5, "reach_idx": 3},
        {"name": "Hurricane Creek", "area_km2": 129.8, "reach_idx": 4},
        {"name": "Williams Cove Confluence", "area_km2": 59.2, "reach_idx": 5},
        {"name": "Guess Creek", "area_km2": 88.5, "reach_idx": 6},
        {"name": "Little Dry Creek-Clear Creek", "area_km2": 47.1, "reach_idx": 7},
        {"name": "Little Paint Creek", "area_km2": 146.6, "reach_idx": 8},
        {"name": "Cole Spring Branch (Woodville Outlet)", "area_km2": 133.9, "reach_idx": 9},
    ]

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

    calibrated_params = {
        "canopy_max_storage_mm": 11.90,
        "vic_b_infilt": 0.265,
        "arno_d1": 0.63,
        "arno_d2": 0.94,
        "baseflow_k": 0.080,
        "karst_conduit_k": 0.593,
        "karst_exchange_k": 0.349,
        "linear_interflow_k": 0.148,
        "bed_conductance_m2_s": 0.0023,
        "initial_gw_storage_mm": 0.08,
        "manning_n": 0.035,
    }

    model = drip.create_distributed_model(
        config=config,
        subbasins=subbasins,
        reaches=reaches,
        lateral_connections=lateral_connections,
        params=calibrated_params,
    )

    # 3. Run simulation
    res = model.run(precip_mm, temp_c, solar_rad=solar_rad_w_m2)
    reach_q = res["reach_streamflow_m3_s"]
    outlet_q = res["streamflow_m3_s"]
    metrics = calculate_signatures(outlet_q, observed_flow)

    # 4. Construct comprehensive dual-panel visualization
    fig = plt.figure(figsize=(16, 9), facecolor="#ffffff")
    gs = fig.add_gridspec(3, 2, width_ratios=[1.0, 1.45], height_ratios=[0.8, 2.0, 1.4], hspace=0.32, wspace=0.22)

    # 4. Construct comprehensive dual-panel visualization
    fig = plt.figure(figsize=(16, 9), facecolor="#ffffff")
    gs = fig.add_gridspec(3, 2, width_ratios=[1.0, 1.45], height_ratios=[0.8, 2.0, 1.4], hspace=0.32, wspace=0.22)

    # -------------------------------------------------------------
    # LEFT PANEL: Exact NHDPlus Sub-basins & River Network Flowlines
    # -------------------------------------------------------------
    ax_map = fig.add_subplot(gs[:, 0])

    import json
    import os
    sub_path = "examples/paint_rock_nhd_subbasins.geojson"
    flow_path = "examples/paint_rock_nhd_flowlines.geojson"

    if os.path.exists(sub_path) and os.path.exists(flow_path):
        with open(sub_path) as f:
            sub_geojson = json.load(f)
        with open(flow_path) as f:
            flow_geojson = json.load(f)

        sub_colors = ["#dbeafe", "#e0e7ff", "#ede9fe", "#fef3c7", "#ecfdf5", "#fee2e2", "#f1f5f9", "#e2e8f0", "#fef9c3", "#dcfce7"]

        # Plot exact NHDPlus HUC-12 subwatershed boundary polygons
        for idx, feat in enumerate(sub_geojson["features"]):
            geom = feat["geometry"]
            c = sub_colors[idx % len(sub_colors)]
            huc_name = feat["properties"].get("hu_12_name", "")
            rings = []
            if geom["type"] == "Polygon":
                rings = geom["coordinates"]
            elif geom["type"] == "MultiPolygon":
                for p in geom["coordinates"]:
                    rings.extend(p)

            for ring in rings:
                poly = Polygon(ring, closed=True, facecolor=c, edgecolor="#64748b", linewidth=0.9, alpha=0.65, zorder=2)
                ax_map.add_patch(poly)

            # Label prominent subbasins at centroid
            if rings:
                ring_pts = np.array(rings[0])
                cx, cy = np.mean(ring_pts[:, 0]), np.mean(ring_pts[:, 1])
                if any(k in huc_name for k in ["Larkin", "Estill", "Hurricane", "Williams", "Guess", "Clear"]):
                    short_name = huc_name.replace("Paint Rock River", "").strip("- ")
                    ax_map.text(cx, cy, short_name, fontsize=7.2, fontweight="bold", color="#1e293b", ha="center", va="center",
                                bbox=dict(boxstyle="round,pad=0.2", facecolor="#ffffff", edgecolor="#cbd5e1", alpha=0.8), zorder=4)

        # Plot exact NHDPlus network flowlines
        for feat in flow_geojson["features"]:
            geom = feat["geometry"]
            name = feat["properties"].get("gnis_name", "")
            lines = []
            if geom["type"] == "LineString":
                lines = [geom["coordinates"]]
            elif geom["type"] == "MultiLineString":
                lines = geom["coordinates"]

            # Main stem Paint Rock is darker/thicker; tributaries are thinner
            is_main = name == "Paint Rock River"
            lw = 2.0 if is_main else 1.1
            color = "#0284c7" if is_main else "#38bdf8"

            for line in lines:
                xs, ys = zip(*line)
                ax_map.plot(xs, ys, color=color, linewidth=lw, zorder=5)

        # Confluence node at Princeton
        ax_map.scatter([-86.23], [34.82], color="#0284c7", s=65, zorder=7, marker="o", edgecolors="#ffffff", linewidth=1.5)
        ax_map.text(-86.23 + 0.015, 34.825, "Princeton\nConfluence", fontsize=8, color="#0f172a", fontweight="bold", zorder=7)

        # USGS Gauge Station 03574500 near Woodville
        ax_map.scatter([-86.30637], [34.62425], color="#dc2626", s=140, marker="*", zorder=8, edgecolors="#ffffff", linewidth=1.5)
        ax_map.annotate(
            "USGS 03574500\n(Woodville Outlet)",
            xy=(-86.30637, 34.62425),
            xytext=(-86.22, 34.620),
            fontsize=8.0,
            fontweight="bold",
            color="#991b1b",
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3),
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#fef2f2", edgecolor="#fca5a5", alpha=0.9),
            zorder=8,
        )

        ax_map.set_xlim(-86.42, -86.03)
        ax_map.set_ylim(34.57, 35.02)
    else:
        # Fallback to schematic polygons if geojson not present
        pass
    ax_map.set_xlabel("Longitude (°W)", fontsize=10, fontweight="bold", color="#334155")
    ax_map.set_ylabel("Latitude (°N)", fontsize=10, fontweight="bold", color="#334155")
    ax_map.set_title("Paint Rock River Distributed Topology\n5 Sub-basins & River Reach Network DAG", fontsize=11.5, fontweight="bold", color="#0f172a", pad=12)
    ax_map.grid(True, linestyle=":", alpha=0.6)

    subbasin_patch = mpatches.Patch(facecolor="#e0e7ff", edgecolor="#64748b", label="Sub-basin (HRU)")
    stream_line = plt.Line2D([], [], color="#0284c7", lw=2.5, label="River Reach (DAG)")
    gauge_marker = plt.Line2D([], [], color="#dc2626", marker="*", linestyle="None", markersize=9, label="USGS 03574500 Gauge")
    ax_map.legend(handles=[subbasin_patch, stream_line, gauge_marker], loc="lower left", frameon=True, fontsize=8.0)

    # -------------------------------------------------------------
    # RIGHT TOP: Hyetograph (Precipitation)
    # -------------------------------------------------------------
    ax_p = fig.add_subplot(gs[0, 1])
    ax_p.bar(dates, precip_mm, color="#3b82f6", width=0.8, alpha=0.85)
    ax_p.set_ylim(max(precip_mm) * 1.35, 0)
    ax_p.set_ylabel("Precip (mm/d)", fontsize=9, fontweight="bold", color="#334155")
    ax_p.grid(True, linestyle="--", alpha=0.4)
    ax_p.tick_params(labelsize=8.5)

    # -------------------------------------------------------------
    # RIGHT MIDDLE: Outlet Hydrograph (Observed vs Simulated)
    # -------------------------------------------------------------
    ax_q = fig.add_subplot(gs[1, 1], sharex=ax_p)
    ax_q.plot(dates, observed_flow, color="#1e293b", linewidth=2.0, label="Observed (USGS 03574500)", alpha=0.9)
    ax_q.plot(dates, outlet_q, color="#e11d48", linewidth=2.0, label="Simulated (drip distributed outlet)", alpha=0.95)
    ax_q.fill_between(dates, observed_flow, outlet_q, color="#fb7185", alpha=0.20, label="Error Residual")

    ax_q.set_ylabel("Discharge (m³/s)", fontsize=9.5, fontweight="bold", color="#334155")
    ax_q.grid(True, linestyle="--", alpha=0.4)
    ax_q.tick_params(labelsize=8.5)
    ax_q.legend(loc="upper right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.5)

    # Metrics scorecard
    metrics_box = (
        f"Distributed Performance:\n"
        f"KGE = {metrics['kge']:.3f}\n"
        f"NSE = {metrics['nse']:.3f}\n"
        f"r   = {metrics['pearson_r']:.3f}\n"
        f"PBIAS = {metrics['pbias_percent']:+.1f}%"
    )
    ax_q.text(0.02, 0.95, metrics_box, transform=ax_q.transAxes, fontsize=8.5, verticalalignment="top",
              bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.9))

    # -------------------------------------------------------------
    # RIGHT BOTTOM: Tributary Streamflow Contributions across NHDPlus DAG
    # -------------------------------------------------------------
    ax_trib = fig.add_subplot(gs[2, 1], sharex=ax_p)
    ax_trib.plot(dates, reach_q[:, 1], color="#2563eb", linewidth=1.4, label="Reach 1: Larkin Fork (104 km²)")
    ax_trib.plot(dates, reach_q[:, 2], color="#7c3aed", linewidth=1.4, label="Reach 2: Estill Fork (167 km²)")
    ax_trib.plot(dates, reach_q[:, 4], color="#059669", linewidth=1.4, label="Reach 4: Hurricane Creek (130 km²)")
    ax_trib.plot(dates, reach_q[:, 5], color="#d97706", linewidth=1.6, linestyle="--", label="Reach 5: Princeton Confluence (518 km²)")

    ax_trib.set_ylabel("Tributary Q (m³/s)", fontsize=9.5, fontweight="bold", color="#334155")
    ax_trib.set_xlabel("Date (Water Year 2023)", fontsize=10, fontweight="bold", color="#334155")
    ax_trib.grid(True, linestyle="--", alpha=0.4)
    ax_trib.tick_params(labelsize=8.5)
    ax_trib.xaxis.set_major_locator(mdates.MonthLocator())
    ax_trib.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax_trib.legend(loc="upper right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.0, ncol=2)

    # Global title
    fig.suptitle("Paint Rock River Distributed Hydrology & Routing Simulation (USGS 03574500)", fontsize=14, fontweight="bold", color="#0f172a", y=0.98)

    output_path = "examples/paint_rock_distributed_visualization.png"
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"Visualization saved to: {output_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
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
        {"name": "Larkin Fork", "area_km2": 260.0, "reach_idx": 0},
        {"name": "Estill Fork", "area_km2": 220.0, "reach_idx": 1},
        {"name": "Hurricane Creek", "area_km2": 200.0, "reach_idx": 2},
        {"name": "Upper Paint Rock", "area_km2": 240.0, "reach_idx": 3},
        {"name": "Lower Paint Rock (Woodville)", "area_km2": 168.0, "reach_idx": 4},
    ]

    reaches = [
        {"reach_idx": 0, "name": "Larkin Fork Reach", "downstream": 3, "length_km": 28.0, "width_m": 18.0, "slope": 0.0022},
        {"reach_idx": 1, "name": "Estill Fork Reach", "downstream": 3, "length_km": 24.0, "width_m": 16.0, "slope": 0.0025},
        {"reach_idx": 2, "name": "Hurricane Creek Reach", "downstream": 3, "length_km": 22.0, "width_m": 14.0, "slope": 0.0032},
        {"reach_idx": 3, "name": "Upper Main Stem Reach", "downstream": 4, "length_km": 32.0, "width_m": 32.0, "slope": 0.0011},
        {"reach_idx": 4, "name": "Lower Main Stem (Woodville Outlet)", "downstream": None, "length_km": 26.0, "width_m": 42.0, "slope": 0.0006},
    ]

    lateral_connections = [
        {"from": 0, "to": 3, "distance_m": 4000.0, "width_m": 1500.0, "transmissivity_m2_s": 0.04},
        {"from": 1, "to": 3, "distance_m": 3500.0, "width_m": 1200.0, "transmissivity_m2_s": 0.04},
        {"from": 2, "to": 3, "distance_m": 3000.0, "width_m": 1000.0, "transmissivity_m2_s": 0.03},
        {"from": 3, "to": 4, "distance_m": 6000.0, "width_m": 2500.0, "transmissivity_m2_s": 0.06},
    ]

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

    # -------------------------------------------------------------
    # LEFT PANEL: Geographic Map of Sub-basins & River Network DAG
    # -------------------------------------------------------------
    ax_map = fig.add_subplot(gs[:, 0])

    # Realistic polygon boundaries for Paint Rock basin (Jackson / Madison Co, AL)
    # Longitude: -86.42 to -86.04; Latitude: 34.58 to 35.00
    poly_larkin = [(-86.32, 35.00), (-86.20, 35.00), (-86.21, 34.82), (-86.26, 34.82), (-86.33, 34.90)]
    poly_estill = [(-86.20, 35.00), (-86.10, 34.98), (-86.13, 34.85), (-86.21, 34.82)]
    poly_hurr   = [(-86.10, 34.98), (-86.05, 34.90), (-86.06, 34.80), (-86.15, 34.81), (-86.21, 34.82)]
    poly_upper  = [(-86.33, 34.90), (-86.26, 34.82), (-86.21, 34.82), (-86.15, 34.81), (-86.22, 34.70), (-86.36, 34.73)]
    poly_lower  = [(-86.36, 34.73), (-86.22, 34.70), (-86.24, 34.60), (-86.34, 34.58), (-86.42, 34.65)]

    colors = ["#dbeafe", "#e0e7ff", "#ede9fe", "#fef3c7", "#ecfdf5"]
    sub_polys = [poly_larkin, poly_estill, poly_hurr, poly_upper, poly_lower]
    sub_names = ["Larkin Fork\n(260 km²)", "Estill Fork\n(220 km²)", "Hurricane Creek\n(200 km²)", "Upper Main Stem\n(240 km²)", "Lower Main Stem\n(168 km²)"]
    centroids = [(-86.28, 34.94), (-86.15, 34.93), (-86.09, 34.88), (-86.28, 34.77), (-86.35, 34.67)]

    for poly_pts, c in zip(sub_polys, colors):
        poly = Polygon(poly_pts, closed=True, facecolor=c, edgecolor="#64748b", linewidth=1.5, alpha=0.9, zorder=2)
        ax_map.add_patch(poly)

    for (cx, cy), name in zip(centroids, sub_names):
        ax_map.text(cx, cy, name, fontsize=8.0, fontweight="bold", color="#1e293b", ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", edgecolor="#cbd5e1", alpha=0.85), zorder=4)

    # Stream reach network lines
    stream_lines = [
        [(-86.26, 34.98), (-86.25, 34.90), (-86.23, 34.82)],
        [(-86.14, 34.95), (-86.17, 34.88), (-86.23, 34.82)],
        [(-86.07, 34.90), (-86.13, 34.84), (-86.23, 34.82)],
        [(-86.23, 34.82), (-86.24, 34.76), (-86.26, 34.70)],
        [(-86.26, 34.70), (-86.28, 34.66), (-86.306, 34.624), (-86.32, 34.58)],
    ]
    reach_widths = [2.2, 2.0, 1.8, 3.5, 4.5]
    reach_labels = ["Reach 0", "Reach 1", "Reach 2", "Reach 3", "Reach 4"]

    for pts, w, lbl in zip(stream_lines, reach_widths, reach_labels):
        xs, ys = zip(*pts)
        ax_map.plot(xs, ys, color="#0284c7", linewidth=w, zorder=5)
        # Midpoint label
        mx, my = xs[len(xs)//2], ys[len(ys)//2]
        ax_map.text(mx + 0.012, my, lbl, fontsize=7.5, color="#0369a1", fontweight="bold", zorder=6)

    # Confluence node at Princeton
    ax_map.scatter([-86.23], [34.82], color="#0284c7", s=70, zorder=7, marker="o", edgecolors="#ffffff", linewidth=1.5)
    ax_map.text(-86.23 + 0.012, 34.825, "Princeton\nConfluence", fontsize=8, color="#0f172a", fontweight="bold", zorder=7)

    # USGS Gauge Station 03574500 near Woodville
    ax_map.scatter([-86.306], [34.624], color="#dc2626", s=130, marker="*", zorder=8, edgecolors="#ffffff", linewidth=1.5)
    ax_map.annotate(
        "USGS 03574500\n(Woodville Outlet)",
        xy=(-86.306, 34.624),
        xytext=(-86.22, 34.620),
        fontsize=8.0,
        fontweight="bold",
        color="#991b1b",
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fef2f2", edgecolor="#fca5a5", alpha=0.9),
        zorder=8,
    )

    # Flow direction arrows
    ax_map.annotate("", xy=(-86.24, 34.87), xytext=(-86.25, 34.92), arrowprops=dict(arrowstyle="->", color="#0284c7", lw=1.8), zorder=6)
    ax_map.annotate("", xy=(-86.20, 34.84), xytext=(-86.17, 34.88), arrowprops=dict(arrowstyle="->", color="#0284c7", lw=1.8), zorder=6)
    ax_map.annotate("", xy=(-86.25, 34.74), xytext=(-86.24, 34.78), arrowprops=dict(arrowstyle="->", color="#0284c7", lw=2.2), zorder=6)
    ax_map.annotate("", xy=(-86.29, 34.64), xytext=(-86.27, 34.68), arrowprops=dict(arrowstyle="->", color="#0284c7", lw=2.5), zorder=6)

    # Map styling
    ax_map.set_xlim(-86.44, -86.02)
    ax_map.set_ylim(34.56, 35.03)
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
    # RIGHT BOTTOM: Tributary Streamflow Contributions
    # -------------------------------------------------------------
    ax_trib = fig.add_subplot(gs[2, 1], sharex=ax_p)
    ax_trib.plot(dates, reach_q[:, 0], color="#2563eb", linewidth=1.4, label="Reach 0: Larkin Fork (260 km²)")
    ax_trib.plot(dates, reach_q[:, 1], color="#7c3aed", linewidth=1.4, label="Reach 1: Estill Fork (220 km²)")
    ax_trib.plot(dates, reach_q[:, 2], color="#059669", linewidth=1.4, label="Reach 2: Hurricane Creek (200 km²)")
    ax_trib.plot(dates, reach_q[:, 3], color="#d97706", linewidth=1.6, linestyle="--", label="Reach 3: Upper Main Stem (720 km² confluence)")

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

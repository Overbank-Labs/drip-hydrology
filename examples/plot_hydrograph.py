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

"""Generate a publication-grade hydrograph plot for the calibrated Paint Rock River model."""

import sys
sys.path.append("examples")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime

import drip
from drip.ai import design_model, calculate_signatures
from paint_rock_river import fetch_openmeteo_weather, fetch_usgs_flow


def main():
    print("Generating hydrograph plot for Paint Rock River (USGS 03574500)...")

    # 1. Fetch data
    start_date = "2023-01-01"
    end_date = "2023-06-30"
    lat, lon = 34.624, -86.306
    basin_area_km2 = 1088.0

    obs_flow_dict = fetch_usgs_flow("03574500", start_date, end_date)
    weather = fetch_openmeteo_weather(lat, lon, start_date, end_date)

    date_strings = weather["time"]
    dates = [datetime.strptime(d, "%Y-%m-%d") for d in date_strings]
    precip_mm = np.array(weather["precipitation_sum"], dtype=np.float64)
    temp_c = np.array(weather["temperature_2m_mean"], dtype=np.float64)
    solar_rad_w_m2 = np.array(weather["shortwave_radiation_sum"], dtype=np.float64) * 1e6 / 86400.0
    observed_flow = np.array([obs_flow_dict.get(d, np.nan) for d in date_strings])

    # 2. Setup calibrated model
    config, _ = design_model(
        "Karst limestone Cumberland Plateau river basin in North Alabama with "
        "dense deciduous forest, alluvial valley, and gaining/losing stream reaches."
    )
    model = drip.Model(config)
    model.set_param("area_m2", basin_area_km2 * 1e6)
    model.set_param("reach_length_m", 65000.0)
    model.set_param("reach_width_m", 35.0)
    model.set_param("reach_slope", 0.0008)

    # Apply calibrated parameters
    model.set_param("canopy_max_storage_mm", 11.90)
    model.set_param("vic_b_infilt", 0.265)
    model.set_param("arno_d1", 0.63)
    model.set_param("arno_d2", 0.94)
    model.set_param("baseflow_k", 0.080)
    model.set_param("karst_conduit_k", 0.593)
    model.set_param("karst_exchange_k", 0.349)
    model.set_param("linear_interflow_k", 0.148)
    model.set_param("bed_conductance_m2_s", 0.0023)
    model.set_param("initial_gw_storage_mm", 0.12)

    # 3. Run simulation
    res = model.run(precip_mm, temp_c, solar_rad=solar_rad_w_m2)
    simulated_flow = res["streamflow_m3_s"]

    # 4. Compute metrics
    metrics = calculate_signatures(simulated_flow, observed_flow)

    # 5. Plot dual-panel hyetograph + hydrograph
    fig, (ax_p, ax_q) = plt.subplots(
        2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [1, 3.2]}
    )
    fig.patch.set_facecolor("#ffffff")

    # Top: Precipitation hyetograph (inverted)
    ax_p.bar(dates, precip_mm, color="#4a90e2", width=0.8, alpha=0.85, label="Precipitation")
    ax_p.set_ylim(max(precip_mm) * 1.35, 0)  # Inverted y-axis
    ax_p.set_ylabel("Precip (mm/d)", fontsize=10, fontweight="bold", color="#2c3e50")
    ax_p.grid(True, linestyle="--", alpha=0.4)
    ax_p.tick_params(labelsize=9)

    # Bottom: Streamflow hydrograph
    ax_q.plot(
        dates,
        observed_flow,
        color="#1f2937",
        linewidth=2.0,
        linestyle="-",
        label="Observed (USGS 03574500)",
        alpha=0.9,
    )
    ax_q.plot(
        dates,
        simulated_flow,
        color="#e11d48",
        linewidth=2.0,
        linestyle="-",
        label="Simulated (drip karst model)",
        alpha=0.95,
    )
    ax_q.fill_between(
        dates,
        observed_flow,
        simulated_flow,
        color="#fb7185",
        alpha=0.20,
        label="Simulation Error Residual",
    )

    ax_q.set_ylabel("Streamflow (m³/s)", fontsize=11, fontweight="bold", color="#2c3e50")
    ax_q.set_xlabel("Date (Water Year 2023)", fontsize=11, fontweight="bold", color="#2c3e50")
    ax_q.set_ylim(0, max(np.nanmax(observed_flow), np.max(simulated_flow)) * 1.15)
    ax_q.grid(True, linestyle="--", alpha=0.5)
    ax_q.tick_params(labelsize=9)

    # Date formatting on X-axis
    ax_q.xaxis.set_major_locator(mdates.MonthLocator())
    ax_q.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    # Performance scorecard box
    stats_text = (
        f"Model Performance:\n"
        f"KGE = {metrics['kge']:.3f}\n"
        f"NSE = {metrics['nse']:.3f}\n"
        f"Pearson r = {metrics['pearson_r']:.3f}\n"
        f"PBIAS = {metrics['pbias_percent']:+.1f}%\n"
        f"Mean Obs = {np.nanmean(observed_flow):.1f} m³/s\n"
        f"Mean Sim = {np.mean(simulated_flow):.1f} m³/s"
    )
    ax_q.text(
        0.02,
        0.95,
        stats_text,
        transform=ax_q.transAxes,
        fontsize=9.5,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.9),
    )

    # Title & Legend
    fig.suptitle(
        "Paint Rock River near Woodville, AL — Observed vs. Calibrated drip Model",
        fontsize=13,
        fontweight="bold",
        color="#0f172a",
        y=0.97,
    )
    ax_q.legend(loc="upper right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=9.5)

    plt.tight_layout()
    output_path = "examples/paint_rock_hydrograph.png"
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"Hydrograph saved to: {output_path}")


if __name__ == "__main__":
    main()

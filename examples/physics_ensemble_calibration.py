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

"""Physics Hypothesis Testing & Calibration Ensemble for Paint Rock River (USGS 03574500).

Tests multiple distinct model physics architectures in drip:
1. Karst Dual-Porosity + VIC + Muskingum-Cunge (Baseline Karst)
2. Green-Ampt Infiltration-Excess + Karst Dual-Porosity + Kinematic Wave
3. Unconfined Water Table + Rutter Canopy + Muskingum-Cunge
4. TOPMODEL Baseflow + VIC + Linear Aquifer
5. Van Genuchten Soil + Nonlinear Power-Law Aquifer + Riverbed Conductance

Calibrates parameters for each physics architecture to discover the best structural physics.
"""

import sys
sys.path.append("examples")
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime

import drip
from drip.ai import calibrate, calculate_signatures
from paint_rock_river import fetch_openmeteo_weather, fetch_usgs_flow


def main():
    print("=" * 85)
    print("🔬 drip: Physics Hypothesis Testing & Structural Model Selection")
    print("Target Gauge: USGS 03574500 (Paint Rock River near Woodville, AL)")
    print("=" * 85)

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

    # 2. Setup NHDPlus 10-catchment network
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

    # 3. Define 5 Distinct Physics Hypotheses
    hypotheses = [
        {
            "name": "Hypothesis 1: Karst Dual-Porosity + VIC + Muskingum-Cunge",
            "short_name": "Karst + VIC + Muskingum",
            "color": "#e11d48",
            "config": drip.ModelConfig(
                canopy="bucket",
                infiltration="vic_variable_infiltration",
                percolation="brooks_corey",
                baseflow="arno",
                groundwater="karst_dual_porosity",
                stream_aquifer="riverbed_conductance",
                routing="muskingum_cunge",
            ),
            "bounds": {
                "initial_gw_storage_mm": (0.02, 0.40),
                "canopy_max_storage_mm": (7.0, 15.0),
                "vic_b_infilt": (0.10, 0.50),
                "arno_d1": (0.20, 2.0),
                "baseflow_k": (0.02, 0.12),
                "karst_conduit_k": (0.35, 0.85),
                "karst_exchange_k": (0.15, 0.50),
                "bed_conductance_m2_s": (0.0005, 0.010),
            },
            "initial": {
                "initial_gw_storage_mm": 0.08,
                "canopy_max_storage_mm": 11.90,
                "vic_b_infilt": 0.265,
                "arno_d1": 0.63,
                "baseflow_k": 0.080,
                "karst_conduit_k": 0.593,
                "karst_exchange_k": 0.349,
                "bed_conductance_m2_s": 0.0023,
            },
        },
        {
            "name": "Hypothesis 2: Green-Ampt Hortonian + Karst + Kinematic Wave",
            "short_name": "Green-Ampt + Karst + Kinematic",
            "color": "#2563eb",
            "config": drip.ModelConfig(
                canopy="bucket",
                infiltration="green_ampt",
                percolation="brooks_corey",
                baseflow="arno",
                groundwater="karst_dual_porosity",
                stream_aquifer="riverbed_conductance",
                routing="kinematic_wave",
            ),
            "bounds": {
                "initial_gw_storage_mm": (0.02, 0.40),
                "canopy_max_storage_mm": (7.0, 15.0),
                "green_ampt_ksat_mm_h": (2.0, 30.0),
                "karst_conduit_k": (0.35, 0.85),
                "karst_exchange_k": (0.15, 0.50),
                "manning_n": (0.025, 0.060),
                "bed_conductance_m2_s": (0.0005, 0.010),
            },
            "initial": {
                "initial_gw_storage_mm": 0.08,
                "canopy_max_storage_mm": 11.90,
                "green_ampt_ksat_mm_h": 10.0,
                "karst_conduit_k": 0.593,
                "karst_exchange_k": 0.349,
                "manning_n": 0.035,
                "bed_conductance_m2_s": 0.0023,
            },
        },
        {
            "name": "Hypothesis 3: Unconfined Water Table + Rutter Canopy + Muskingum",
            "short_name": "WaterTable + Rutter + Muskingum",
            "color": "#059669",
            "config": drip.ModelConfig(
                canopy="rutter",
                infiltration="vic_variable_infiltration",
                percolation="brooks_corey",
                baseflow="arno",
                groundwater="unconfined_water_table",
                stream_aquifer="riverbed_conductance",
                routing="muskingum_cunge",
            ),
            "bounds": {
                "initial_gw_storage_mm": (0.02, 0.40),
                "canopy_max_storage_mm": (7.0, 15.0),
                "vic_b_infilt": (0.10, 0.50),
                "arno_d1": (0.20, 2.0),
                "baseflow_k": (0.02, 0.12),
                "bed_conductance_m2_s": (0.0005, 0.010),
            },
            "initial": {
                "initial_gw_storage_mm": 0.08,
                "canopy_max_storage_mm": 11.90,
                "vic_b_infilt": 0.265,
                "arno_d1": 0.63,
                "baseflow_k": 0.080,
                "bed_conductance_m2_s": 0.0023,
            },
        },
        {
            "name": "Hypothesis 4: TOPMODEL Baseflow + VIC + Linear Aquifer",
            "short_name": "TOPMODEL + Linear Aquifer",
            "color": "#d97706",
            "config": drip.ModelConfig(
                canopy="bucket",
                infiltration="vic_variable_infiltration",
                percolation="brooks_corey",
                baseflow="topmodel",
                groundwater="linear_reservoir",
                stream_aquifer="one_way_gaining",
                routing="muskingum_cunge",
            ),
            "bounds": {
                "initial_gw_storage_mm": (0.02, 0.40),
                "canopy_max_storage_mm": (7.0, 15.0),
                "vic_b_infilt": (0.10, 0.50),
                "baseflow_k": (0.01, 0.10),
            },
            "initial": {
                "initial_gw_storage_mm": 0.08,
                "canopy_max_storage_mm": 11.90,
                "vic_b_infilt": 0.265,
                "baseflow_k": 0.04,
            },
        },
        {
            "name": "Hypothesis 5: Van Genuchten Soil + Nonlinear Aquifer + Riverbed Conductance",
            "short_name": "Van Genuchten + Nonlinear Aquifer",
            "color": "#7c3aed",
            "config": drip.ModelConfig(
                canopy="bucket",
                infiltration="vic_variable_infiltration",
                percolation="van_genuchten",
                baseflow="power_law",
                groundwater="nonlinear_power_law",
                stream_aquifer="riverbed_conductance",
                routing="muskingum_cunge",
            ),
            "bounds": {
                "initial_gw_storage_mm": (0.02, 0.40),
                "canopy_max_storage_mm": (7.0, 15.0),
                "vic_b_infilt": (0.10, 0.50),
                "baseflow_k": (0.01, 0.10),
                "bed_conductance_m2_s": (0.0005, 0.010),
            },
            "initial": {
                "initial_gw_storage_mm": 0.08,
                "canopy_max_storage_mm": 11.90,
                "vic_b_infilt": 0.265,
                "baseflow_k": 0.04,
                "bed_conductance_m2_s": 0.0023,
            },
        },
    ]

    results = []

    # 4. Calibrate each physics hypothesis
    for idx, hyp in enumerate(hypotheses):
        print(f"\n[{idx + 1}/5] Calibrating {hyp['name']}...")
        model = drip.create_distributed_model(
            config=hyp["config"],
            subbasins=subbasins,
            reaches=reaches,
            lateral_connections=lateral_connections,
        )

        t0 = time.time()
        best_p, eval_res = calibrate(
            model=model,
            precip_mm=precip_mm,
            temp_c=temp_c,
            observed_flow=observed_flow,
            solar_rad=solar_rad_w_m2,
            parameter_bounds=hyp["bounds"],
            initial_values=hyp["initial"],
            max_evals=350,
            metric="kge",
            area_scale=1.0,
            seed=42 + idx,
        )
        elapsed = time.time() - t0

        sigs = eval_res["metrics"]
        print(f"    Finished in {elapsed:.2f}s | KGE: {sigs['kge']:.3f} | NSE: {sigs['nse']:.3f} | r: {sigs['pearson_r']:.3f} | PBIAS: {sigs['pbias_percent']:+.1f}%")

        results.append({
            "hypothesis": hyp,
            "params": best_p,
            "metrics": sigs,
            "simulated_flow": eval_res["simulated_flow"],
        })

    # 5. Rank and print comparison table
    results.sort(key=lambda x: x["metrics"]["kge"], reverse=True)

    print("\n" + "=" * 85)
    print("🏆 Physics Hypothesis Ranking (Sorted by Kling-Gupta Efficiency):")
    print("=" * 85)
    print(f" Rank | Hypothesis Architecture                   |   KGE   |   NSE   |    r    |  PBIAS  | RMSE ")
    print("-" * 85)
    for rank, res in enumerate(results, 1):
        m = res["metrics"]
        name = res["hypothesis"]["short_name"]
        print(f"  #{rank}  | {name:40s} | {m['kge']:7.3f} | {m['nse']:7.3f} | {m['pearson_r']:7.3f} | {m['pbias_percent']:+6.1f}% | {m['rmse']:5.1f}")
    print("-" * 85)

    # 6. Generate comparison plot
    fig, (ax_p, ax_q) = plt.subplots(
        2, 1, figsize=(14, 8), sharex=True, gridspec_kw={"height_ratios": [0.8, 3.2]}
    )
    fig.patch.set_facecolor("#ffffff")

    # Hyetograph
    ax_p.bar(dates, precip_mm, color="#3b82f6", width=0.8, alpha=0.85)
    ax_p.set_ylim(max(precip_mm) * 1.35, 0)
    ax_p.set_ylabel("Precip (mm/d)", fontsize=9.5, fontweight="bold", color="#334155")
    ax_p.grid(True, linestyle="--", alpha=0.4)

    # Hydrographs
    ax_q.plot(dates, observed_flow, color="#0f172a", linewidth=2.4, label="Observed (USGS 03574500)", zorder=10)

    for res in results:
        hyp = res["hypothesis"]
        m = res["metrics"]
        label = f"{hyp['short_name']} (KGE={m['kge']:.3f}, NSE={m['nse']:.3f})"
        ax_q.plot(dates, res["simulated_flow"], color=hyp["color"], linewidth=1.6, alpha=0.85, label=label)

    ax_q.set_ylabel("Outlet Discharge (m³/s)", fontsize=10.5, fontweight="bold", color="#334155")
    ax_q.set_xlabel("Date (Water Year 2023)", fontsize=10.5, fontweight="bold", color="#334155")
    ax_q.grid(True, linestyle="--", alpha=0.4)
    ax_q.xaxis.set_major_locator(mdates.MonthLocator())
    ax_q.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax_q.legend(loc="upper right", frameon=True, fontsize=8.5, facecolor="#ffffff", edgecolor="#cbd5e1")

    fig.suptitle(
        "Paint Rock River Structural Model Selection: 5 Physics Hypotheses Calibrated against USGS 03574500",
        fontsize=13,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )

    plt.tight_layout()
    out_path = "examples/physics_ensemble_comparison.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"\nEnsemble comparison hydrograph saved to: {out_path}")


if __name__ == "__main__":
    main()

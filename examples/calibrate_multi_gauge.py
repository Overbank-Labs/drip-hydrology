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

"""Multi-Gauge Calibration for the Paint Rock River Basin using drip.

Simultaneously calibrates against two USGS stream gauges:
1. Headwater Gauge: USGS 03574100 (Estill Fork at Estillfork, AL - Reach 2)
2. Basin Outlet Gauge: USGS 03574500 (Paint Rock River near Woodville, AL - Reach 9)

Multi-objective function: Maximize J = 0.5 * KGE(Estill Fork) + 0.5 * KGE(Woodville Outlet)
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
from drip.ai import calculate_signatures
from paint_rock_river import fetch_openmeteo_weather, fetch_usgs_flow


def main():
    print("=" * 80)
    print("🎯 drip: Multi-Gauge Calibration for Paint Rock River Basin")
    print("Gauge 1 (Headwater): USGS 03574100 (Estill Fork at Estillfork, AL)")
    print("Gauge 2 (Outlet):    USGS 03574500 (Paint Rock River near Woodville, AL)")
    print("=" * 80)

    # 1. Setup exact NHDPlus 10-catchment model
    config = drip.ModelConfig(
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

    base_params = {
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
    }

    model = drip.create_distributed_model(config, subbasins, reaches, params=base_params)

    # 2. Fetch data for BOTH gauges (2023-01-01 to 2023-06-30)
    start_date = "2023-01-01"
    end_date = "2023-06-30"
    lat, lon = 34.624, -86.306

    print(f"\n[1] Fetching USGS Observations for Both Gauges ({start_date} to {end_date})...")
    estill_obs_dict = fetch_usgs_flow("03574100", start_date, end_date)
    woodville_obs_dict = fetch_usgs_flow("03574500", start_date, end_date)
    weather = fetch_openmeteo_weather(lat, lon, start_date, end_date)

    date_strings = weather["time"]
    dates = [datetime.strptime(d, "%Y-%m-%d") for d in date_strings]
    precip_mm = np.array(weather["precipitation_sum"], dtype=np.float64)
    temp_c = np.array(weather["temperature_2m_mean"], dtype=np.float64)
    solar_rad_w_m2 = np.array(weather["shortwave_radiation_sum"], dtype=np.float64) * 1e6 / 86400.0

    obs_estill = np.array([estill_obs_dict.get(d, np.nan) for d in date_strings])
    obs_woodville = np.array([woodville_obs_dict.get(d, np.nan) for d in date_strings])

    print(f"    Loaded {len(dates)} daily records:")
    print(f"    • Estill Fork Gauge (03574100): Mean = {np.nanmean(obs_estill):.2f} m³/s")
    print(f"    • Woodville Gauge (03574500):   Mean = {np.nanmean(obs_woodville):.2f} m³/s")

    # 3. Uncalibrated baseline multi-gauge evaluation
    res_base = model.run(precip_mm, temp_c, solar_rad=solar_rad_w_m2)
    sim_base_reaches = res_base["reach_streamflow_m3_s"]
    base_kge_estill = calculate_signatures(sim_base_reaches[:, 2], obs_estill)["kge"]
    base_kge_woodville = calculate_signatures(sim_base_reaches[:, 9], obs_woodville)["kge"]
    base_multi_obj = 0.5 * base_kge_estill + 0.5 * base_kge_woodville

    print(f"\n[2] Baseline Performance Before Multi-Gauge Calibration:")
    print(f"    • Estill Fork KGE:    {base_kge_estill:.3f}")
    print(f"    • Woodville KGE:      {base_kge_woodville:.3f}")
    print(f"    • Multi-Gauge Score:  {base_multi_obj:.3f}")

    # 4. Multi-Gauge DDS Calibration Loop
    print("\n[3] Running Multi-Gauge DDS Optimization Loop...")
    print("    Objective: Maximize J = 0.5 * KGE(Estill Fork) + 0.5 * KGE(Woodville Outlet)")

    param_bounds = {
        "initial_gw_storage_mm": (0.02, 0.40),
        # Estill Fork headwater parameters (Reach 2)
        "canopy_max_storage_mm_2": (6.0, 15.0),
        "vic_b_infilt_2": (0.15, 0.50),
        "karst_conduit_k_2": (0.35, 0.85),
        # Other headwater forks (Larkin & Hurricane)
        "canopy_max_storage_mm_0": (6.0, 15.0),
        "vic_b_infilt_0": (0.15, 0.50),
        "canopy_max_storage_mm_4": (6.0, 15.0),
        "vic_b_infilt_4": (0.15, 0.50),
        # Valley reaches and downstream riverbed exchange
        "canopy_max_storage_mm_5": (6.0, 15.0),
        "canopy_max_storage_mm_9": (6.0, 15.0),
        "vic_b_infilt_9": (0.10, 0.45),
        "arno_d1_9": (0.20, 2.0),
        "baseflow_k": (0.02, 0.12),
        "bed_conductance_m2_s_9": (0.0005, 0.010),
        "manning_n": (0.025, 0.050),
    }

    initial_vals = {
        "initial_gw_storage_mm": 0.08,
        "canopy_max_storage_mm_2": 11.90,
        "vic_b_infilt_2": 0.265,
        "karst_conduit_k_2": 0.593,
        "canopy_max_storage_mm_0": 11.90,
        "vic_b_infilt_0": 0.265,
        "canopy_max_storage_mm_4": 11.90,
        "vic_b_infilt_4": 0.265,
        "canopy_max_storage_mm_5": 11.90,
        "canopy_max_storage_mm_9": 11.90,
        "vic_b_infilt_9": 0.265,
        "arno_d1_9": 0.63,
        "baseflow_k": 0.080,
        "bed_conductance_m2_s_9": 0.0023,
        "manning_n": 0.035,
    }

    param_names = list(param_bounds.keys())
    lows = np.array([param_bounds[k][0] for k in param_names])
    highs = np.array([param_bounds[k][1] for k in param_names])
    current_x = np.array([initial_vals[k] for k in param_names])
    best_x = current_x.copy()

    def eval_multi_gauge(x_vec: np.ndarray) -> tuple[float, float, float]:
        model.reset()
        for k, v in zip(param_names, x_vec):
            model.set_param(k, float(v))
        res = model.run(precip_mm, temp_c, solar_rad=solar_rad_w_m2)
        flows = res["reach_streamflow_m3_s"]
        q_estill = flows[:, 2]
        q_woodville = flows[:, 9]

        kge_1 = calculate_signatures(q_estill, obs_estill)["kge"]
        kge_2 = calculate_signatures(q_woodville, obs_woodville)["kge"]
        obj = 0.5 * kge_1 + 0.5 * kge_2
        return obj, kge_1, kge_2

    best_obj, best_kge_estill, best_kge_woodville = eval_multi_gauge(best_x)

    rng = np.random.default_rng(42)
    max_evals = 500
    r = 0.2
    t0 = time.time()

    for step in range(1, max_evals + 1):
        p = 1.0 - (np.log(step) / np.log(max_evals)) if max_evals > 1 else 1.0
        mask = rng.random(len(param_names)) < p
        if not np.any(mask):
            mask[rng.integers(0, len(param_names))] = True

        candidate_x = best_x.copy()
        sigma = r * (highs - lows)
        perturb = rng.normal(0.0, sigma)
        candidate_x[mask] += perturb[mask]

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

        score, k1, k2 = eval_multi_gauge(candidate_x)
        if score > best_obj:
            best_obj = score
            best_kge_estill = k1
            best_kge_woodville = k2
            best_x = candidate_x.copy()

    elapsed = time.time() - t0
    best_params = {k: float(v) for k, v in zip(param_names, best_x)}

    print(f"\n[4] Multi-Gauge Optimization Complete in {elapsed:.2f}s (500 evaluations)!")
    print(f"    Speed: {(elapsed / 500) * 1000:.2f} ms / multi-reach simulation")

    # Final run
    model.reset()
    for k, v in best_params.items():
        model.set_param(k, v)
    final_res = model.run(precip_mm, temp_c, solar_rad=solar_rad_w_m2)
    final_flows = final_res["reach_streamflow_m3_s"]
    sim_estill = final_flows[:, 2]
    sim_woodville = final_flows[:, 9]

    final_estill_sigs = calculate_signatures(sim_estill, obs_estill)
    final_woodville_sigs = calculate_signatures(sim_woodville, obs_woodville)

    print("\n[5] Multi-Gauge Score Comparison:")
    print("    Metric                  | Baseline | Multi-Gauge Calibrated | Improvement")
    print("    ------------------------+----------+------------------------+------------")
    print(f"    Combined J Score        | {base_multi_obj:8.3f} | {best_obj:22.3f} | {best_obj - base_multi_obj:+11.3f}")
    print(f"    Estill Fork KGE (Reach 2)| {base_kge_estill:8.3f} | {final_estill_sigs['kge']:22.3f} | {final_estill_sigs['kge'] - base_kge_estill:+11.3f}")
    print(f"    Estill Fork NSE         | {calculate_signatures(sim_base_reaches[:, 2], obs_estill)['nse']:8.3f} | {final_estill_sigs['nse']:22.3f} | {final_estill_sigs['nse'] - calculate_signatures(sim_base_reaches[:, 2], obs_estill)['nse']:+11.3f}")
    print(f"    Woodville KGE (Reach 9) | {base_kge_woodville:8.3f} | {final_woodville_sigs['kge']:22.3f} | {final_woodville_sigs['kge'] - base_kge_woodville:+11.3f}")
    print(f"    Woodville NSE           | {calculate_signatures(sim_base_reaches[:, 9], obs_woodville)['nse']:8.3f} | {final_woodville_sigs['nse']:22.3f} | {final_woodville_sigs['nse'] - calculate_signatures(sim_base_reaches[:, 9], obs_woodville)['nse']:+11.3f}")

    # 5. Dual-gauge plot
    fig, (ax_p, ax_e, ax_w) = plt.subplots(
        3, 1, figsize=(14, 9), sharex=True, gridspec_kw={"height_ratios": [0.8, 2.0, 2.0]}
    )
    fig.patch.set_facecolor("#ffffff")

    # Hyetograph
    ax_p.bar(dates, precip_mm, color="#3b82f6", width=0.8, alpha=0.85)
    ax_p.set_ylim(max(precip_mm) * 1.35, 0)
    ax_p.set_ylabel("Precip (mm/d)", fontsize=9, fontweight="bold", color="#334155")
    ax_p.grid(True, linestyle="--", alpha=0.4)

    # Estill Fork (Headwater Gauge)
    ax_e.plot(dates, obs_estill, color="#1e293b", linewidth=1.8, label="Observed (USGS 03574100 Estill Fork)")
    ax_e.plot(dates, sim_estill, color="#7c3aed", linewidth=1.8, label="Simulated (drip Reach 2)")
    ax_e.fill_between(dates, obs_estill, sim_estill, color="#c4b5fd", alpha=0.25)
    ax_e.set_ylabel("Estill Fork Q (m³/s)", fontsize=9.5, fontweight="bold", color="#334155")
    ax_e.grid(True, linestyle="--", alpha=0.4)
    ax_e.legend(loc="upper right", frameon=True, fontsize=8.5)
    ax_e.text(0.02, 0.93, f"Headwater Score:\nKGE = {final_estill_sigs['kge']:.3f}\nNSE = {final_estill_sigs['nse']:.3f}\nr = {final_estill_sigs['pearson_r']:.3f}",
              transform=ax_e.transAxes, fontsize=8.5, verticalalignment="top",
              bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.9))

    # Woodville (Outlet Gauge)
    ax_w.plot(dates, obs_woodville, color="#1e293b", linewidth=1.8, label="Observed (USGS 03574500 Woodville Outlet)")
    ax_w.plot(dates, sim_woodville, color="#e11d48", linewidth=1.8, label="Simulated (drip Reach 9 Outlet)")
    ax_w.fill_between(dates, obs_woodville, sim_woodville, color="#fca5a5", alpha=0.25)
    ax_w.set_ylabel("Woodville Q (m³/s)", fontsize=9.5, fontweight="bold", color="#334155")
    ax_w.set_xlabel("Date (Water Year 2023)", fontsize=10, fontweight="bold", color="#334155")
    ax_w.grid(True, linestyle="--", alpha=0.4)
    ax_w.legend(loc="upper right", frameon=True, fontsize=8.5)
    ax_w.text(0.02, 0.93, f"Outlet Score:\nKGE = {final_woodville_sigs['kge']:.3f}\nNSE = {final_woodville_sigs['nse']:.3f}\nr = {final_woodville_sigs['pearson_r']:.3f}",
              transform=ax_w.transAxes, fontsize=8.5, verticalalignment="top",
              bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.9))

    ax_w.xaxis.set_major_locator(mdates.MonthLocator())
    ax_w.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    fig.suptitle("Paint Rock River Multi-Gauge Calibration (Headwater: USGS 03574100 | Outlet: USGS 03574500)",
                 fontsize=13, fontweight="bold", color="#0f172a", y=0.98)

    plt.tight_layout()
    out_fig = "examples/paint_rock_multi_gauge_hydrograph.png"
    plt.savefig(out_fig, dpi=200, bbox_inches="tight")
    print(f"\nMulti-gauge hydrograph saved to: {out_fig}")


if __name__ == "__main__":
    main()

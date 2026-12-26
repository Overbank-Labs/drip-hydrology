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

"""End-to-End Neural Parameter Estimation for Paint Rock River using drip's Rust Neural Engine.

Trains a pure Rust Neural Network (candle-nn) to predict bounded hydrological parameters
from static sub-basin attributes (area, slope, plateau-vs-valley morphology), calibrated
simultaneously against two USGS stream gauges:
1. Headwater Gauge: USGS 03574100 (Estill Fork at Estillfork, AL - Reach 2)
2. Outlet Gauge:    USGS 03574500 (Paint Rock River near Woodville, AL - Reach 9)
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
    print("=" * 85)
    print("🧠 drip: Neural Parameter Estimation & Differentiable Hydrology in Rust")
    print("Multi-Gauge Learning: USGS 03574100 (Estill Fork) + USGS 03574500 (Woodville Outlet)")
    print("=" * 85)

    # 1. 10 NHDPlus Sub-basins with physical attributes
    # Features: [Area_km2, Stream_Slope, Plateau_Morphology_Index]
    # Plateau_Morphology_Index: 1.0 = steep sandstone plateau rim; 0.0 = alluvial karst valley floor
    subbasins = [
        {"name": "Lick Fork", "area_km2": 56.1, "reach_idx": 0, "slope": 0.0079, "morph": 1.0},
        {"name": "Larkin Fork", "area_km2": 104.2, "reach_idx": 1, "slope": 0.0049, "morph": 0.9},
        {"name": "Estill Fork", "area_km2": 166.7, "reach_idx": 2, "slope": 0.0035, "morph": 0.8},
        {"name": "Williams Creek", "area_km2": 62.5, "reach_idx": 3, "slope": 0.0065, "morph": 1.0},
        {"name": "Hurricane Creek", "area_km2": 129.8, "reach_idx": 4, "slope": 0.0051, "morph": 0.9},
        {"name": "Williams Cove Confluence", "area_km2": 59.2, "reach_idx": 5, "slope": 0.0020, "morph": 0.3},
        {"name": "Guess Creek", "area_km2": 88.5, "reach_idx": 6, "slope": 0.0018, "morph": 0.2},
        {"name": "Little Dry Creek", "area_km2": 47.1, "reach_idx": 7, "slope": 0.0015, "morph": 0.2},
        {"name": "Little Paint Creek", "area_km2": 146.6, "reach_idx": 8, "slope": 0.0012, "morph": 0.1},
        {"name": "Cole Spring Branch (Woodville)", "area_km2": 133.9, "reach_idx": 9, "slope": 0.0008, "morph": 0.0},
    ]

    reaches = [
        {"reach_idx": 0, "downstream": 1, "length_km": 16.6, "slope": 0.0079},
        {"reach_idx": 1, "downstream": 5, "length_km": 18.3, "slope": 0.0049},
        {"reach_idx": 2, "downstream": 5, "length_km": 24.0, "slope": 0.0035},
        {"reach_idx": 3, "downstream": 4, "length_km": 15.0, "slope": 0.0065},
        {"reach_idx": 4, "downstream": 5, "length_km": 25.0, "slope": 0.0051},
        {"reach_idx": 5, "downstream": 6, "length_km": 18.0, "slope": 0.0020},
        {"reach_idx": 6, "downstream": 7, "length_km": 21.5, "slope": 0.0018},
        {"reach_idx": 7, "downstream": 8, "length_km": 16.0, "slope": 0.0015},
        {"reach_idx": 8, "downstream": 9, "length_km": 22.0, "slope": 0.0012},
        {"reach_idx": 9, "downstream": None, "length_km": 18.0, "slope": 0.0008},
    ]

    areas_m2 = [s["area_km2"] * 1e6 for s in subbasins]
    sub_to_reach = [s["reach_idx"] for s in subbasins]
    downstreams = [r["downstream"] for r in reaches]
    lengths_m = [r["length_km"] * 1000.0 for r in reaches]
    slopes = [r["slope"] for r in reaches]

    # Sub-basin static attributes matrix [10, 3]
    attrs = np.array([
        [s["area_km2"] / 100.0, s["slope"] * 100.0, s["morph"]]
        for s in subbasins
    ], dtype=np.float32)

    # Physical parameter bounds (realistic winter-spring ranges)
    # 0: canopy_max_storage_mm (1.5 - 4.0 mm for leaf-off deciduous forest)
    # 1: vic_b_infilt (0.10 - 0.60 for partial-area saturation runoff)
    # 2: arno_d1 (0.3 - 2.5 mm/d for vadose percolation)
    # 3: arno_d2 (0.50 - 0.95)
    # 4: baseflow_k (0.02 - 0.10 for slow matrix baseflow)
    # 5: karst_conduit_k (0.35 - 0.85 for fast conduit stormflow)
    # 6: karst_exchange_k (0.10 - 0.40)
    # 7: bed_conductance_m2_s (0.0005 - 0.0080)
    bounds_min = [1.5, 0.10, 0.30, 0.50, 0.02, 0.35, 0.10, 0.0005]
    bounds_max = [4.0, 0.60, 2.50, 0.95, 0.10, 0.85, 0.40, 0.0080]

    # 2. Fetch observations & weather (2023-01-01 to 2023-06-30)
    start_date = "2023-01-01"
    end_date = "2023-06-30"
    lat, lon = 34.624, -86.306

    print(f"\n[1] Fetching Gauge Observations ({start_date} to {end_date})...")
    estill_obs_dict = fetch_usgs_flow("03574100", start_date, end_date)
    woodville_obs_dict = fetch_usgs_flow("03574500", start_date, end_date)
    weather = fetch_openmeteo_weather(lat, lon, start_date, end_date)

    date_strings = weather["time"]
    dates = [datetime.strptime(d, "%Y-%m-%d") for d in date_strings]
    n_days = len(dates)

    p_1d = np.array(weather["precipitation_sum"], dtype=np.float32)
    t_1d = np.array(weather["temperature_2m_mean"], dtype=np.float32)

    # Broadcast weather to [T, N_hru]
    p_2d = np.tile(p_1d[:, None], (1, 10))
    t_2d = np.tile(t_1d[:, None], (1, 10))

    obs_estill = np.array([estill_obs_dict.get(d, 0.0) for d in date_strings], dtype=np.float32)
    obs_woodville = np.array([woodville_obs_dict.get(d, 0.0) for d in date_strings], dtype=np.float32)

    # 3. Instantiate Rust Neural Trainer with Full Differentiable Physics Config
    print("\n[2] Initializing Differentiable Neural-Physics Engine in Rust (candle)...")
    config = drip.ModelConfig(
        canopy="bucket",
        snow="temp_index",
        et="penman_monteith",
        infiltration="vic_variable_infiltration",
        percolation="brooks_corey",
        baseflow="arno",
        groundwater="karst_dual_porosity",
        routing="muskingum_cunge",
        dt_seconds=86400.0,
    )
    trainer = drip.NeuralTrainer(
        subbasin_areas_m2=areas_m2,
        subbasin_to_reach=sub_to_reach,
        downstream_reaches=downstreams,
        in_features=3,
        bounds_min=bounds_min,
        bounds_max=bounds_max,
        reach_lengths_m=lengths_m,
        reach_slopes=slopes,
        dt_seconds=86400.0,
        config=config,
    )

    # Evaluate untrained initial neural state
    sim_init = trainer.simulate(attrs, p_2d, t_2d)
    kge_init_estill = calculate_signatures(sim_init[:, 2], obs_estill)["kge"]
    kge_init_outlet = calculate_signatures(sim_init[:, 9], obs_woodville)["kge"]

    print(f"    Initial Untrained Score: Estill KGE = {kge_init_estill:.3f} | Woodville KGE = {kge_init_outlet:.3f}")

    # 4. Train Neural Network with AdamW in Rust
    epochs = 120
    lr = 0.04
    print(f"\n[3] Training Neural Parameter Estimator with AdamW in pure Rust ({epochs} epochs, lr={lr})...")
    t0 = time.time()
    loss_history = trainer.train(
        attributes=attrs,
        precip_mm=p_2d,
        temp_c=t_2d,
        gauge_indices=[2, 9],  # Estill Fork (Reach 2) & Woodville (Reach 9)
        gauge_observations=[obs_estill, obs_woodville],
        gauge_weights=[0.5, 0.5],
        epochs=epochs,
        lr=lr,
    )
    elapsed = time.time() - t0

    print(f"    Training completed in {elapsed:.2f} seconds ({elapsed / epochs * 1000:.2f} ms/epoch)!")
    print(f"    Initial Loss (1 - KGE): {loss_history[0]:.4f} -> Final Loss: {loss_history[-1]:.4f}")

    # 5. Predict Physical Parameters with Trained Neural Network
    pred_params = trainer.predict_parameters(attrs)
    print("\n[4] Parameters Learned by the Neural Network from Sub-basin Physical Attributes:")
    print("    Sub-basin Name           | Area (km²) | Morph | Canopy (mm) | Infilt (b) | Conduit K (1/d)")
    print("    -------------------------+------------+-------+-------------+------------+----------------")
    for i, s in enumerate(subbasins):
        c_mm = pred_params[i, 0]
        b = pred_params[i, 1]
        k_c = pred_params[i, 5]
        print(f"    {s['name']:24s} | {s['area_km2']:10.1f} | {s['morph']:5.1f} | {c_mm:11.2f} | {b:10.3f} | {k_c:15.3f}")

    # 6. Simulate Trained Hydrographs
    sim_final = trainer.simulate(attrs, p_2d, t_2d)
    q_estill_final = sim_final[:, 2]
    q_woodville_final = sim_final[:, 9]

    sigs_estill = calculate_signatures(q_estill_final, obs_estill)
    sigs_woodville = calculate_signatures(q_woodville_final, obs_woodville)

    print("\n[5] Post-Training Verification on Both Gauges:")
    print("    Gauge                      | Metric   | Initial | Neural Trained | Gain")
    print("    ---------------------------+----------+---------+----------------+-------")
    print(f"    Estill Fork (USGS 03574100)| KGE      | {kge_init_estill:7.3f} | {sigs_estill['kge']:14.3f} | {sigs_estill['kge'] - kge_init_estill:+6.3f}")
    print(f"    Estill Fork (Reach 2)      | NSE      | {calculate_signatures(sim_init[:, 2], obs_estill)['nse']:7.3f} | {sigs_estill['nse']:14.3f} | {sigs_estill['nse'] - calculate_signatures(sim_init[:, 2], obs_estill)['nse']:+6.3f}")
    print(f"    Woodville (USGS 03574500)  | KGE      | {kge_init_outlet:7.3f} | {sigs_woodville['kge']:14.3f} | {sigs_woodville['kge'] - kge_init_outlet:+6.3f}")
    print(f"    Woodville Outlet (Reach 9) | NSE      | {calculate_signatures(sim_init[:, 9], obs_woodville)['nse']:7.3f} | {sigs_woodville['nse']:14.3f} | {sigs_woodville['nse'] - calculate_signatures(sim_init[:, 9], obs_woodville)['nse']:+6.3f}")

    # 7. Generate Neural Training & Hydrograph Figure
    fig = plt.figure(figsize=(15, 9), facecolor="#ffffff")
    gs = fig.add_gridspec(3, 2, width_ratios=[1.0, 1.4], height_ratios=[0.8, 1.8, 1.8], hspace=0.35, wspace=0.22)

    # Top Left: AdamW Loss Curve
    ax_loss = fig.add_subplot(gs[0, 0])
    ax_loss.plot(range(1, epochs + 1), loss_history, color="#2563eb", linewidth=2.0)
    ax_loss.set_title("Rust AdamW Neural Training Convergence", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax_loss.set_xlabel("Epoch", fontsize=9, fontweight="bold", color="#334155")
    ax_loss.set_ylabel("Multi-Gauge Loss (1 - KGE)", fontsize=9, fontweight="bold", color="#334155")
    ax_loss.grid(True, linestyle="--", alpha=0.4)

    # Bottom Left: Learned Parameter vs. Plateau Morphology Index
    ax_param = fig.add_subplot(gs[1:, 0])
    morphs = [s["morph"] for s in subbasins]
    b_vals = pred_params[:, 1]
    conduit_vals = pred_params[:, 5]

    ax_param.scatter(morphs, b_vals, color="#e11d48", s=80, label="Learned Infiltration $b$", zorder=5)
    ax_param.scatter(morphs, conduit_vals, color="#059669", s=80, marker="^", label="Learned Conduit $K$ (1/d)", zorder=5)

    for i, s in enumerate(subbasins):
        ax_param.annotate(s["name"], (morphs[i] + 0.02, b_vals[i]), fontsize=7.5, color="#334155")

    ax_param.set_xlabel("Plateau Morphology Index (0 = Valley Floor, 1 = Mountain Rim)", fontsize=10, fontweight="bold", color="#334155")
    ax_param.set_ylabel("Predicted Parameter Value", fontsize=10, fontweight="bold", color="#334155")
    ax_param.set_title("Neural Network Regionalization:\nParameters Conditioned on Basin Morphology", fontsize=11, fontweight="bold", color="#0f172a")
    ax_param.grid(True, linestyle="--", alpha=0.4)
    ax_param.legend(loc="upper left", frameon=True, fontsize=8.5)

    # Top Right: Hyetograph
    ax_p = fig.add_subplot(gs[0, 1])
    ax_p.bar(dates, p_1d, color="#3b82f6", width=0.8, alpha=0.85)
    ax_p.set_ylim(max(p_1d) * 1.35, 0)
    ax_p.set_ylabel("Precip (mm/d)", fontsize=8.5, fontweight="bold", color="#334155")
    ax_p.grid(True, linestyle="--", alpha=0.4)

    # Middle Right: Estill Fork Hydrograph
    ax_e = fig.add_subplot(gs[1, 1], sharex=ax_p)
    ax_e.plot(dates, obs_estill, color="#1e293b", linewidth=1.8, label="Observed (USGS 03574100 Estill Fork)")
    ax_e.plot(dates, q_estill_final, color="#7c3aed", linewidth=1.8, label=f"Neural Sim (KGE={sigs_estill['kge']:.3f})")
    ax_e.set_ylabel("Estill Fork Q (m³/s)", fontsize=9, fontweight="bold", color="#334155")
    ax_e.grid(True, linestyle="--", alpha=0.4)
    ax_e.legend(loc="upper right", frameon=True, fontsize=8.5)

    # Bottom Right: Woodville Outlet Hydrograph
    ax_w = fig.add_subplot(gs[2, 1], sharex=ax_p)
    ax_w.plot(dates, obs_woodville, color="#1e293b", linewidth=1.8, label="Observed (USGS 03574500 Woodville Outlet)")
    ax_w.plot(dates, q_woodville_final, color="#e11d48", linewidth=1.8, label=f"Neural Sim (KGE={sigs_woodville['kge']:.3f}, NSE={sigs_woodville['nse']:.3f})")
    ax_w.set_ylabel("Woodville Q (m³/s)", fontsize=9, fontweight="bold", color="#334155")
    ax_w.set_xlabel("Date (Water Year 2023)", fontsize=10, fontweight="bold", color="#334155")
    ax_w.grid(True, linestyle="--", alpha=0.4)
    ax_w.legend(loc="upper right", frameon=True, fontsize=8.5)
    ax_w.xaxis.set_major_locator(mdates.MonthLocator())
    ax_w.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    fig.suptitle("Paint Rock River: Pure Rust Differentiable Neural Parameter Estimation", fontsize=13, fontweight="bold", color="#0f172a", y=0.98)

    fig.subplots_adjust(top=0.93, bottom=0.08, left=0.07, right=0.97, hspace=0.35, wspace=0.22)
    out_path = "examples/paint_rock_neural_results.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"\nNeural-physics plot saved to: {out_path}")


if __name__ == "__main__":
    main()

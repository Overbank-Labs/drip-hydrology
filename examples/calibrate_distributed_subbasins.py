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

"""Multi-Subbasin Calibration of the Distributed Paint Rock River Model.

Optimizes individual sub-basin parameters across the 5 sub-basins:
- Larkin Fork (260 km²)
- Estill Fork (220 km²)
- Hurricane Creek (200 km²)
- Upper Paint Rock Valley (240 km²)
- Lower Paint Rock at Woodville (168 km²)
"""

import sys
sys.path.append("examples")
import time
import numpy as np
import drip
from drip.ai import calibrate, calculate_signatures
from paint_rock_river import fetch_openmeteo_weather, fetch_usgs_flow


def main():
    print("=" * 80)
    print("🎯 drip: Multi-Subbasin Optimization for Paint Rock River (USGS 03574500)")
    print("=" * 80)

    # 1. Physics configuration
    config = drip.ModelConfig(
        groundwater="karst_dual_porosity",
        stream_aquifer="riverbed_conductance",
        routing="muskingum_cunge",
        dt_seconds=86400.0,
    )

    # 2. Sub-basin & Reach DAG
    subbasins = [
        {"name": "Larkin Fork", "area_km2": 260.0, "reach_idx": 0},
        {"name": "Estill Fork", "area_km2": 220.0, "reach_idx": 1},
        {"name": "Hurricane Creek", "area_km2": 200.0, "reach_idx": 2},
        {"name": "Upper Paint Rock", "area_km2": 240.0, "reach_idx": 3},
        {"name": "Lower Paint Rock", "area_km2": 168.0, "reach_idx": 4},
    ]
    reaches = [
        {"reach_idx": 0, "downstream": 3, "length_km": 28.0, "width_m": 18.0, "slope": 0.0022},
        {"reach_idx": 1, "downstream": 3, "length_km": 24.0, "width_m": 16.0, "slope": 0.0025},
        {"reach_idx": 2, "downstream": 3, "length_km": 22.0, "width_m": 14.0, "slope": 0.0032},
        {"reach_idx": 3, "downstream": 4, "length_km": 32.0, "width_m": 32.0, "slope": 0.0011},
        {"reach_idx": 4, "downstream": None, "length_km": 26.0, "width_m": 42.0, "slope": 0.0006},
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
        "initial_gw_storage_mm": 0.12,
    }

    model = drip.create_distributed_model(config, subbasins, reaches, params=base_params)

    # 3. Fetch data
    start_date = "2023-01-01"
    end_date = "2023-06-30"
    lat, lon = 34.624, -86.306

    obs_flow_dict = fetch_usgs_flow("03574500", start_date, end_date)
    weather = fetch_openmeteo_weather(lat, lon, start_date, end_date)

    dates = weather["time"]
    precip_mm = np.array(weather["precipitation_sum"], dtype=np.float64)
    temp_c = np.array(weather["temperature_2m_mean"], dtype=np.float64)
    solar_rad_w_m2 = np.array(weather["shortwave_radiation_sum"], dtype=np.float64) * 1e6 / 86400.0
    observed_flow = np.array([obs_flow_dict.get(d, np.nan) for d in dates])

    # Baseline distributed evaluation
    base_res = model.run(precip_mm, temp_c, solar_rad=solar_rad_w_m2)
    base_sigs = calculate_signatures(base_res["streamflow_m3_s"], observed_flow)

    print(f"\n[1] Baseline Uniform Distributed Metrics (Lumped Parameters Applied Uniformly):")
    print(f"    KGE:       {base_sigs['kge']:.3f}")
    print(f"    NSE:       {base_sigs['nse']:.3f}")
    print(f"    Pearson r: {base_sigs['pearson_r']:.3f}")
    print(f"    PBIAS:     {base_sigs['pbias_percent']:.1f}%\n")

    # 4. Multi-subbasin parameter bounds and initial values
    bounds = {
        "initial_gw_storage_mm": (0.05, 1.0),
        # Headwaters (Larkin, Estill, Hurricane: steep Cumberland sandstone plateau)
        "canopy_max_storage_mm_0": (8.0, 15.0),
        "vic_b_infilt_0": (0.15, 0.50),
        "karst_conduit_k_0": (0.40, 0.85),
        "canopy_max_storage_mm_1": (8.0, 15.0),
        "vic_b_infilt_1": (0.15, 0.50),
        "karst_conduit_k_1": (0.40, 0.85),
        "canopy_max_storage_mm_2": (8.0, 15.0),
        "vic_b_infilt_2": (0.15, 0.50),
        "karst_conduit_k_2": (0.40, 0.85),
        # Valley reaches (Upper Main Stem & Lower Main Stem: alluvial karst floor)
        "canopy_max_storage_mm_3": (8.0, 15.0),
        "vic_b_infilt_3": (0.10, 0.45),
        "arno_d1_3": (0.2, 2.0),
        "karst_conduit_k_3": (0.40, 0.85),
        "bed_conductance_m2_s_3": (0.001, 0.010),
        "canopy_max_storage_mm_4": (8.0, 15.0),
        "vic_b_infilt_4": (0.10, 0.45),
        "arno_d1_4": (0.2, 2.0),
        "karst_conduit_k_4": (0.40, 0.85),
        "bed_conductance_m2_s_4": (0.001, 0.010),
    }

    initial_vals = {
        "initial_gw_storage_mm": 0.12,
        "canopy_max_storage_mm_0": 11.90,
        "canopy_max_storage_mm_1": 11.90,
        "canopy_max_storage_mm_2": 11.90,
        "canopy_max_storage_mm_3": 11.90,
        "canopy_max_storage_mm_4": 11.90,
        "vic_b_infilt_0": 0.265,
        "vic_b_infilt_1": 0.265,
        "vic_b_infilt_2": 0.265,
        "vic_b_infilt_3": 0.265,
        "vic_b_infilt_4": 0.265,
        "karst_conduit_k_0": 0.593,
        "karst_conduit_k_1": 0.593,
        "karst_conduit_k_2": 0.593,
        "karst_conduit_k_3": 0.593,
        "karst_conduit_k_4": 0.593,
        "arno_d1_3": 0.63,
        "arno_d1_4": 0.63,
        "bed_conductance_m2_s_3": 0.0023,
        "bed_conductance_m2_s_4": 0.0023,
    }

    print("[2] Running Multi-Subbasin Dynamically Dimensioned Search (DDS)...")
    print("    Optimizing 19 parameters across all 5 sub-basins independently...")

    t0 = time.time()
    best_params, eval_res = calibrate(
        model=model,
        precip_mm=precip_mm,
        temp_c=temp_c,
        observed_flow=observed_flow,
        solar_rad=solar_rad_w_m2,
        parameter_bounds=bounds,
        initial_values=initial_vals,
        max_evals=600,
        metric="kge",
        area_scale=1.0,
        seed=42,
    )
    elapsed = time.time() - t0

    cal_sigs = eval_res["metrics"]

    print(f"\n[3] Calibration Finished in {elapsed:.2f}s (600 multi-reach simulations evaluated)!")
    print(f"    Speed: {(elapsed / 600) * 1000:.2f} ms / run")

    print(f"\n[4] Performance Comparison:")
    print(f"    Metric            | Uniform Distributed | Subbasin-Calibrated | Improvement")
    print(f"    ------------------+---------------------+---------------------+------------")
    print(f"    Kling-Gupta (KGE) | {base_sigs['kge']:19.3f} | {cal_sigs['kge']:19.3f} | {cal_sigs['kge'] - base_sigs['kge']:+11.3f}")
    print(f"    Nash-Sutcliffe    | {base_sigs['nse']:19.3f} | {cal_sigs['nse']:19.3f} | {cal_sigs['nse'] - base_sigs['nse']:+11.3f}")
    print(f"    Pearson r         | {base_sigs['pearson_r']:19.3f} | {cal_sigs['pearson_r']:19.3f} | {cal_sigs['pearson_r'] - base_sigs['pearson_r']:+11.3f}")
    print(f"    Percent Bias (PBIAS)| {base_sigs['pbias_percent']:18.1f}% | {cal_sigs['pbias_percent']:18.1f}% | {abs(base_sigs['pbias_percent']) - abs(cal_sigs['pbias_percent']):+10.1f}% reduction")
    print(f"    RMSE (m³/s)       | {base_sigs['rmse']:19.2f} | {cal_sigs['rmse']:19.2f} | {base_sigs['rmse'] - cal_sigs['rmse']:+11.2f} m³/s")

    print(f"\n[5] Optimal Sub-basin Parameters & Physical Insights:")
    print(f"    BEST_PARAMS_DICT = {best_params}")
    print("    • Headwater Infiltration (vic_b_infilt):")
    print(f"        Larkin:    {best_params['vic_b_infilt_0']:.3f} (flashier plateau runoff)")
    print(f"        Estill:    {best_params['vic_b_infilt_1']:.3f} (flashier plateau runoff)")
    print(f"        Hurricane: {best_params['vic_b_infilt_2']:.3f} (flashier plateau runoff)")
    print("    • Valley Infiltration (vic_b_infilt):")
    print(f"        Upper Main:{best_params['vic_b_infilt_3']:.3f} (flatter, higher valley infiltration)")
    print(f"        Lower Main:{best_params['vic_b_infilt_4']:.3f} (flatter, higher valley infiltration)")
    print("    • Riverbed Conductance (bed_conductance_m2_s):")
    print(f"        Upper Main:{best_params['bed_conductance_m2_s_3']:.4f} m²/s")
    print(f"        Lower Main:{best_params['bed_conductance_m2_s_4']:.4f} m²/s (higher alluvial conductivity)")


if __name__ == "__main__":
    main()

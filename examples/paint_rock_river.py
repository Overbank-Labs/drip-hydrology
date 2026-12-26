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

"""Example: Simulating the Paint Rock River near Woodville, AL (USGS 03574500) using drip.

Paint Rock River is a high-biodiversity tributary of the Tennessee River in North Alabama,
draining ~420 sq mi (1,088 km²) of the Cumberland Plateau with karst limestone geology.
"""

import json
import urllib.request
import numpy as np
import drip
from drip.ai import design_model, diagnose


def fetch_usgs_flow(site_id: str, start_date: str, end_date: str) -> dict[str, float]:
    """Fetch daily mean streamflow from USGS NWIS in m³/s."""
    url = (
        f"https://waterservices.usgs.gov/nwis/dv/?format=json&sites={site_id}"
        f"&startDT={start_date}&endDT={end_date}&statCd=00003&parameterCd=00060"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "drip-hydrology-example"})
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    values = data["value"]["timeSeries"][0]["values"][0]["value"]
    flow_by_date = {}
    for entry in values:
        dt = entry["dateTime"].split("T")[0]
        cfs_str = entry["value"]
        if cfs_str != "-999999":
            flow_cms = float(cfs_str) * 0.0283168  # cfs to m³/s
            flow_by_date[dt] = flow_cms
    return flow_by_date


def fetch_openmeteo_weather(lat: float, lon: float, start_date: str, end_date: str) -> dict:
    """Fetch daily precipitation, temperature, and solar radiation from Open-Meteo."""
    url = (
        f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}"
        f"&start_date={start_date}&end_date={end_date}"
        "&daily=precipitation_sum,temperature_2m_mean,temperature_2m_max,temperature_2m_min,shortwave_radiation_sum"
        "&timezone=America%2FChicago"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "drip-hydrology-example"})
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["daily"]


def main():
    print("=" * 70)
    print("💧 drip: Paint Rock River Basin Hydrology Example")
    print("USGS Gauge: 03574500 (Paint Rock River near Woodville, AL)")
    print("=" * 70)

    # 1. Use AI/rules to configure physics tailored to North Alabama karst
    basin_description = (
        "Karst limestone Cumberland Plateau river basin in North Alabama with "
        "dense deciduous forest cover, sandstone plateau rims, alluvial valleys, "
        "and gaining/losing reaches."
    )
    config, rationale = design_model(basin_description)
    print(f"\n[1] Selected Physics Pipeline:\n    {rationale}\n")

    # 2. Fetch real data for spring 2023 (Jan - Jun)
    start_date = "2023-01-01"
    end_date = "2023-06-30"
    lat, lon = 34.624, -86.306  # Woodville gauge coordinates

    print(f"[2] Fetching USGS observations and weather ({start_date} to {end_date})...")
    obs_flow_dict = fetch_usgs_flow("03574500", start_date, end_date)
    weather = fetch_openmeteo_weather(lat, lon, start_date, end_date)

    dates = weather["time"]
    precip_mm = np.array(weather["precipitation_sum"], dtype=np.float64)
    temp_c = np.array(weather["temperature_2m_mean"], dtype=np.float64)
    # Convert MJ/m²/day to approximate mean W/m²
    solar_rad_w_m2 = np.array(weather["shortwave_radiation_sum"], dtype=np.float64) * 1e6 / 86400.0

    observed_flow = np.array([obs_flow_dict.get(d, np.nan) for d in dates])
    n_days = len(dates)
    print(f"    Loaded {n_days} daily records. Total precip: {np.sum(precip_mm):.1f} mm.")

    # 3. Initialize drip model and set basin geometry
    basin_area_km2 = 1088.0
    model = drip.Model(config)
    model.set_param("area_m2", basin_area_km2 * 1e6)
    model.set_param("reach_length_m", 65000.0)
    model.set_param("reach_width_m", 35.0)
    model.set_param("reach_slope", 0.0008)
    # Apply calibrated karst parameters for North Alabama
    model.set_param("canopy_max_storage_mm", 11.9)
    model.set_param("vic_b_infilt", 0.265)
    model.set_param("arno_d1", 0.63)
    model.set_param("arno_d2", 0.94)
    model.set_param("baseflow_k", 0.08)
    model.set_param("karst_conduit_k", 0.59)
    model.set_param("karst_exchange_k", 0.35)
    model.set_param("initial_gw_storage_mm", 0.12)

    # 4. Run simulation in Rust (releases Python GIL)
    print("\n[3] Running simulation in Rust engine...")
    results = model.run(
        precip_mm=precip_mm,
        temp_c=temp_c,
        solar_rad=solar_rad_w_m2,
    )
    simulated_flow = results["streamflow_m3_s"]
    balance_error = results["cumulative_balance_error_m3"]

    print(f"    Simulation finished.")
    print(f"    Cumulative domain water balance error: {balance_error:.6f} m³ (strict mass conservation)")

    # 5. Evaluate and diagnose simulation against USGS observations
    print("\n[4] Diagnostic Evaluation against USGS 03574500:")
    eval_res = diagnose(simulated=simulated_flow, observed=observed_flow)

    metrics = eval_res["metrics"]
    print(f"    Kling-Gupta Efficiency (KGE): {metrics['kge']:.3f}")
    print(f"    Nash-Sutcliffe Efficiency (NSE): {metrics['nse']:.3f}")
    print(f"    Pearson Correlation (r):       {metrics['pearson_r']:.3f}")
    print(f"    Percent Bias (PBIAS):          {metrics['pbias_percent']:.1f}%")
    print(f"    Mean Observed Flow:            {np.nanmean(observed_flow):.2f} m³/s")
    print(f"    Mean Simulated Flow:           {np.mean(simulated_flow):.2f} m³/s")

    print("\n[5] AI Diagnostic Notes:")
    for note in eval_res["diagnostic_notes"]:
        print(f"    • {note}")

    # Print first few peak flow dates
    print("\n[6] Sample Hydrograph Preview:")
    print("    Date       | Precip (mm) | Sim Flow (m³/s) | Obs Flow (m³/s)")
    print("    " + "-" * 56)
    for i in range(15, 25):  # Sample window during January winter storms
        d = dates[i]
        p = precip_mm[i]
        sim_q = simulated_flow[i]
        obs_q = observed_flow[i]
        print(f"    {d} | {p:11.1f} | {sim_q:15.2f} | {obs_q:15.2f}")


if __name__ == "__main__":
    main()

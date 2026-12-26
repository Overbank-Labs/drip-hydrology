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

"""Data acquisition and grid pre-processing for Utah / Provo / Spanish Fork Basin.

Downloads and builds:
1. 1 km DEM and slope rasters via USGS 3DEP Elevation ImageServer.
2. Official NHDPlus HUC-12 catchments & flowlines via EPA REST services.
3. 6 years (WY 2019-2024: 2018-10-01 to 2024-09-30) of 1 km daily NetCDF weather
   forcings downscaled from University of Idaho GridMET (pr, temp, srad, vs, vpd).
4. USGS daily NWIS streamflow observations for natural-flow headwater gauges:
   - USGS 10154200: Provo River near Woodland, UT (Upper Provo)
   - USGS 10164500: American Fork above Upper Powerplant (American Fork)
   - USGS 10153100: Hobble Creek at Springville, UT (Hobble Creek)
   - USGS 10150500: Spanish Fork at Castilla, UT (Upper Spanish Fork)
"""

import io
import json
import os
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

import matplotlib.path as mpath
import netCDF4
import numpy as np
import pandas as pd
from PIL import Image
from scipy.interpolate import RegularGridInterpolator

DATA_DIR = Path("examples/data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Domain boundaries (approx. 111 km N-S x 120 km E-W)
NORTH = 40.75
SOUTH = 39.75
WEST = -112.25
EAST = -110.85

NY = 111
NX = 120

LATS = np.linspace(NORTH, SOUTH, NY)  # North to South row indices
LONS = np.linspace(WEST, EAST, NX)    # West to East col indices


def fetch_usgs_3dep_elevation() -> tuple[np.ndarray, np.ndarray]:
    """Fetch 1 km DEM from USGS 3DEP ImageServer."""
    elev_file = DATA_DIR / "elevation_m.npy"
    slope_file = DATA_DIR / "slope.npy"

    if elev_file.exists() and slope_file.exists():
        print(f"  • Loading existing DEM and slope from {elev_file}...")
        return np.load(elev_file), np.load(slope_file)

    print("  • Fetching 1 km DEM from USGS 3DEP ImageServer...")
    base = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
    params = {
        "bbox": f"{WEST},{SOUTH},{EAST},{NORTH}",
        "bboxSR": "4326",
        "size": f"{NX},{NY}",
        "imageSR": "4326",
        "format": "tiff",
        "pixelType": "F32",
        "f": "json",
    }
    url = f"{base}?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "drip-hydrology-utah"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        meta = json.loads(resp.read().decode("utf-8"))

    tif_url = meta["href"]
    req_tif = urllib.request.Request(tif_url, headers={"User-Agent": "drip-hydrology-utah"})
    with urllib.request.urlopen(req_tif, timeout=60) as resp:
        tif_bytes = resp.read()

    img = Image.open(io.BytesIO(tif_bytes))
    elev = np.array(img, dtype=np.float64)

    # Compute slope magnitude (m/m) via gradient (dx ~ 1000m, dy ~ 1000m)
    gy, gx = np.gradient(elev, 1000.0, 1000.0)
    slope = np.maximum(1e-4, np.sqrt(gx**2 + gy**2))

    np.save(elev_file, elev)
    np.save(slope_file, slope)
    print(f"  • Saved elevation grid [{elev.min():.1f}m to {elev.max():.1f}m] and slope to {elev_file}")
    return elev, slope


def fetch_nhdplus_hydrography() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    """Fetch HUC-12 catchments from EPA NHDPlus REST API and rasterize mask, cell_to_reach, and land_cover."""
    mask_file = DATA_DIR / "mask.npy"
    reach_file = DATA_DIR / "cell_to_reach.npy"
    lc_file = DATA_DIR / "land_cover.npy"
    fdir_file = DATA_DIR / "flow_dir.npy"
    reaches_json = DATA_DIR / "utah_basin_reaches.json"

    if mask_file.exists() and reach_file.exists() and lc_file.exists() and fdir_file.exists():
        print(f"  • Loading existing watershed mask and reach maps from {DATA_DIR}...")
        with open(reaches_json, "r", encoding="utf-8") as f:
            reaches_meta = json.load(f)
        return np.load(mask_file), np.load(reach_file), np.load(lc_file), np.load(fdir_file), reaches_meta

    print("  • Querying EPA NHDPlus REST API for HUC-12 catchments in 16020201, 16020202, 16020203...")
    base_url = "https://watersgeo.epa.gov/arcgis/rest/services/NHDPlus/NHDPlus/MapServer/7/query"
    params = {
        "where": "huc_8 IN ('16020201', '16020202', '16020203')",
        "outFields": "huc_8,huc_12,hu_12_name,area_sqkm",
        "f": "geojson",
        "outSR": "4326",
    }
    url = f"{base_url}?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "drip-hydrology-utah"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        huc_geojson = json.loads(resp.read().decode("utf-8"))

    # Define the 8 reaches DAG:
    # 0: Upper Provo River (USGS 10154200 near Woodland) -> 1
    # 1: Middle & Lower Provo River (to Utah Lake) -> 6
    # 2: American Fork (USGS 10164500 ab Upper Powerplant) -> 6
    # 3: Hobble Creek (USGS 10153100 at Springville) -> 6
    # 4: Spanish Fork at Castilla (USGS 10150500) -> 5
    # 5: Lower Spanish Fork (to Utah Lake) -> 6
    # 6: Utah Lake & Direct Valley Tributaries -> 7
    # 7: Jordan River Outlet -> None
    reaches_meta = [
        {"reach_idx": 0, "name": "Upper Provo River (USGS 10154200)", "downstream": 1, "length_km": 36.0, "width_m": 18.0, "slope": 0.008},
        {"reach_idx": 1, "name": "Middle & Lower Provo River", "downstream": 6, "length_km": 42.0, "width_m": 25.0, "slope": 0.003},
        {"reach_idx": 2, "name": "American Fork (USGS 10164500)", "downstream": 6, "length_km": 24.0, "width_m": 12.0, "slope": 0.015},
        {"reach_idx": 3, "name": "Hobble Creek (USGS 10153100)", "downstream": 6, "length_km": 28.0, "width_m": 14.0, "slope": 0.007},
        {"reach_idx": 4, "name": "Upper Spanish Fork (USGS 10150500)", "downstream": 5, "length_km": 48.0, "width_m": 22.0, "slope": 0.005},
        {"reach_idx": 5, "name": "Lower Spanish Fork", "downstream": 6, "length_km": 22.0, "width_m": 28.0, "slope": 0.002},
        {"reach_idx": 6, "name": "Utah Lake & Direct Catchments", "downstream": 7, "length_km": 35.0, "width_m": 5000.0, "slope": 0.0001},
        {"reach_idx": 7, "name": "Jordan River Outlet", "downstream": None, "length_km": 15.0, "width_m": 35.0, "slope": 0.0005},
    ]

    with open(reaches_json, "w", encoding="utf-8") as f:
        json.dump(reaches_meta, f, indent=2)

    # Grid point coordinates
    lon_2d, lat_2d = np.meshgrid(LONS, LATS)
    pts = np.column_stack([lon_2d.ravel(), lat_2d.ravel()])

    mask_arr = np.zeros((NY, NX), dtype=bool)
    reach_arr = np.full((NY, NX), 6, dtype=np.int32)  # Default reach 6 (Utah Lake direct)

    print(f"  • Rasterizing {len(huc_geojson['features'])} HUC-12 catchment polygons onto 1 km grid...")
    for feat in huc_geojson["features"]:
        props = feat.get("properties", {})
        h12 = str(props.get("huc_12", ""))
        geom = feat.get("geometry", {})

        # Determine contributing reach index
        if h12.startswith("1602020301") or h12 == "160202030202":
            target_r = 0  # Upper Provo above Woodland (USGS 10154200)
        elif h12.startswith("16020203"):
            target_r = 1  # Middle & Lower Provo River (to Utah Lake)
        elif h12 in ("160202010801", "160202010802"):
            target_r = 2  # American Fork above Upper Powerplant (USGS 10164500)
        elif h12 in ("160202020401", "160202020402", "160202020403", "1602020404", "160202020404"):
            target_r = 3  # Hobble Creek at Springville (USGS 10153100)
        elif (
            h12.startswith("1602020201")
            or h12.startswith("1602020202")
            or h12.startswith("1602020203")
            or h12 == "160202020501"
        ):
            target_r = 4  # Spanish Fork at Castilla (USGS 10150500)
        elif h12.startswith("1602020205") or h12 == "160202020405":
            target_r = 5  # Lower Spanish Fork (to Utah Lake)
        else:
            target_r = 6  # Utah Lake & direct valley tributaries

        rings = []
        if geom.get("type") == "Polygon":
            rings = geom.get("coordinates", [])
        elif geom.get("type") == "MultiPolygon":
            for poly in geom.get("coordinates", []):
                rings.extend(poly)

        for ring in rings:
            if len(ring) < 3:
                continue
            path = mpath.Path(ring)
            in_poly = path.contains_points(pts).reshape((NY, NX))
            mask_arr |= in_poly
            reach_arr[in_poly] = target_r

    # Land cover raster generation
    elev_file = DATA_DIR / "elevation_m.npy"
    elev = np.load(elev_file)

    lc_arr = np.full((NY, NX), "grassland", dtype=object)
    # Montane forest in upper elevations (> 2050 m)
    lc_arr[elev >= 2050.0] = "forest"
    # Valley floor cropland in lower elevations (< 1520 m)
    lc_arr[elev < 1520.0] = "cropland"
    # Utah Lake open water body (~380 km² at Lat 40.10 - 40.35, Lon -111.95 - -111.75, Elev < 1372m)
    lake_mask = (lat_2d >= 40.10) & (lat_2d <= 40.35) & (lon_2d >= -111.95) & (lon_2d <= -111.75) & (elev <= 1374.0)
    lc_arr[lake_mask] = "wetland"

    # D8 flow direction from elevation gradient (steepest descent)
    # D8 code: 1=E, 2=SE, 4=S, 8=SW, 16=W, 32=NW, 64=N, 128=NE
    D8_DELTAS = [(0, 1, 1), (1, 1, 2), (1, 0, 4), (1, -1, 8), (0, -1, 16), (-1, -1, 32), (-1, 0, 64), (-1, 1, 128)]
    fdir_arr = np.zeros((NY, NX), dtype=np.int32)

    for r in range(NY):
        for c in range(NX):
            if not mask_arr[r, c]:
                continue
            max_drop = 0.0
            best_code = 0
            z_cur = elev[r, c]
            for dr, dc, code in D8_DELTAS:
                nr, nc = r + dr, c + dc
                if 0 <= nr < NY and 0 <= nc < NX and mask_arr[nr, nc]:
                    dist = 1000.0 * (1.414 if dr != 0 and dc != 0 else 1.0)
                    drop = (z_cur - elev[nr, nc]) / dist
                    if drop > max_drop:
                        max_drop = drop
                        best_code = code
            fdir_arr[r, c] = best_code

    np.save(mask_file, mask_arr)
    np.save(reach_file, reach_arr)
    np.save(lc_file, lc_arr)
    np.save(fdir_file, fdir_arr)

    print(f"  • Watershed Mask: {np.sum(mask_arr)} active 1 km cells (~{np.sum(mask_arr)} km²).")
    for r_idx in range(8):
        count = np.sum((reach_arr == r_idx) & mask_arr)
        print(f"    - Reach {r_idx} ({reaches_meta[r_idx]['name']}): {count} km²")

    return mask_arr, reach_arr, lc_arr, fdir_arr, reaches_meta


def fetch_gridmet_forcings() -> Path:
    """Download GridMET daily variables for WY2019-2024 and interpolate to 1 km NetCDF."""
    nc_out = DATA_DIR / "utah_basin_gridmet_1km_wy2019_2024.nc"
    if nc_out.exists():
        print(f"  • Using existing GridMET 1 km NetCDF forcings at {nc_out}...")
        return nc_out

    print("  • Fetching 6 years (WY2019-2024) of GridMET NetCDF forcings from Univ. of Idaho THREDDS...")
    start_date = "2018-10-01"
    end_date = "2024-09-30"

    var_configs = [
        ("pr", "precipitation_amount", "precip_mm"),
        ("tmmn", "daily_minimum_temperature", "temp_min_k"),
        ("tmmx", "daily_maximum_temperature", "temp_max_k"),
        ("srad", "daily_mean_shortwave_radiation_at_surface", "solar_rad"),
        ("vs", "daily_mean_wind_speed", "wind_speed"),
        ("vpd", "daily_mean_vapor_pressure_deficit", "vpd_kpa"),
    ]

    base_thredds = "http://thredds.northwestknowledge.net:8080/thredds/ncss/grid"
    gridmet_data: dict[str, np.ndarray] = {}
    g_lats = None
    g_lons = None
    time_len = None

    for agg_name, nc_var, out_var in var_configs:
        t0 = time.time()
        url = (
            f"{base_thredds}/agg_met_{agg_name}_1979_CurrentYear_CONUS.nc"
            f"?var={nc_var}&north={NORTH}&west={WEST}&east={EAST}&south={SOUTH}"
            f"&disableLLSubset=on&disableProjSubset=on&horizStride=1"
            f"&time_start={start_date}T00%3A00%3A00Z&time_end={end_date}T00%3A00%3A00Z"
            "&timeStride=1&accept=netcdf"
        )
        print(f"    Downloading {agg_name} ({out_var})...", end="", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "drip-hydrology-utah"})
        with urllib.request.urlopen(req, timeout=120) as resp, tempfile.NamedTemporaryFile(suffix=".nc") as tmp:
            tmp.write(resp.read())
            tmp.flush()
            nc = netCDF4.Dataset(tmp.name)
            arr = nc.variables[nc_var][:]
            if g_lats is None:
                g_lats = np.array(nc.variables["lat"][:])
                g_lons = np.array(nc.variables["lon"][:])
                time_len = arr.shape[0]
            gridmet_data[out_var] = np.array(arr, dtype=np.float32)
        print(f" done ({len(gridmet_data[out_var])} days, {time.time()-t0:.1f}s)")

    # Construct derived variables:
    # Mean temperature in Celsius: (T_min + T_max) / 2 - 273.15
    t_mean_c = ((gridmet_data["temp_min_k"] + gridmet_data["temp_max_k"]) / 2.0) - 273.15
    # Saturated vapor pressure (Tetens formula in kPa)
    es_kpa = 0.61078 * np.exp(17.27 * t_mean_c / (t_mean_c + 237.3))
    # Actual vapor pressure in kPa
    ea_kpa = np.maximum(0.05, es_kpa - gridmet_data["vpd_kpa"])

    # Interpolate from GridMET (~4 km) onto 1 km grid (111 x 120)
    print("  • Bilinearly interpolating GridMET variables onto 1 km target raster (111 x 120)...")
    # GridMET latitudes are descending or ascending
    sort_lat_idx = np.argsort(g_lats)
    g_lats_sorted = g_lats[sort_lat_idx]

    # Target coordinates
    t_lats_rev = LATS[::-1]  # ascending for RegularGridInterpolator
    mesh_lats, mesh_lons = np.meshgrid(t_lats_rev, LONS, indexing="ij")
    eval_pts = np.column_stack([mesh_lats.ravel(), mesh_lons.ravel()])

    def interp_field_3d(field_3d: np.ndarray) -> np.ndarray:
        out = np.zeros((time_len, NY, NX), dtype=np.float32)
        for t in range(time_len):
            slice_sorted = field_3d[t][sort_lat_idx, :]
            interp = RegularGridInterpolator((g_lats_sorted, g_lons), slice_sorted, bounds_error=False, fill_value=None)
            res = interp(eval_pts).reshape((NY, NX))
            out[t] = res[::-1, :]  # flip back to North-South (NY, NX)
        return out

    p_1km = interp_field_3d(gridmet_data["precip_mm"])
    t_1km = interp_field_3d(t_mean_c)
    srad_1km = interp_field_3d(gridmet_data["solar_rad"])
    vs_1km = interp_field_3d(gridmet_data["wind_speed"])
    ea_1km = interp_field_3d(ea_kpa)

    # Note: GridMET is already topographically downscaled to PRISM elevation normals (4 km),
    # so bilinear interpolation directly preserves realistic mountain lapse rates without
    # adding redundant manual elevation adjustments.

    # Save to CF-compliant NetCDF4
    print(f"  • Writing compiled NetCDF forcing file to {nc_out}...")
    dates_pd = pd.date_range(start=start_date, periods=time_len, freq="D")
    date_strs = [d.strftime("%Y-%m-%d") for d in dates_pd]

    with netCDF4.Dataset(nc_out, "w", format="NETCDF4") as ds:
        ds.createDimension("time", time_len)
        ds.createDimension("lat", NY)
        ds.createDimension("lon", NX)

        v_time = ds.createVariable("time", "i4", ("time",))
        v_time[:] = np.arange(time_len)
        v_time.units = f"days since {start_date}"

        v_lat = ds.createVariable("lat", "f4", ("lat",))
        v_lat[:] = LATS
        v_lat.units = "degrees_north"

        v_lon = ds.createVariable("lon", "f4", ("lon",))
        v_lon[:] = LONS
        v_lon.units = "degrees_east"

        v_pr = ds.createVariable("precip_mm", "f4", ("time", "lat", "lon"), zlib=True)
        v_pr[:] = p_1km
        v_pr.units = "mm"

        v_t = ds.createVariable("temp_c", "f4", ("time", "lat", "lon"), zlib=True)
        v_t[:] = t_1km
        v_t.units = "degC"

        v_sr = ds.createVariable("solar_rad", "f4", ("time", "lat", "lon"), zlib=True)
        v_sr[:] = srad_1km
        v_sr.units = "W/m2"

        v_vp = ds.createVariable("vapor_press", "f4", ("time", "lat", "lon"), zlib=True)
        v_vp[:] = ea_1km
        v_vp.units = "kPa"

        v_ws = ds.createVariable("wind_speed", "f4", ("time", "lat", "lon"), zlib=True)
        v_ws[:] = vs_1km
        v_ws.units = "m/s"

    print(f"  • NetCDF dataset saved successfully ({nc_out.stat().st_size / (1024*1024):.1f} MB)!")
    return nc_out


def fetch_usgs_observations() -> Path:
    """Fetch daily mean discharge from USGS NWIS for the 4 key natural-flow headwater gauges."""
    csv_out = DATA_DIR / "utah_basin_usgs_obs.csv"
    if csv_out.exists():
        print(f"  • Using existing USGS NWIS observations at {csv_out}...")
        return csv_out

    print("  • Fetching daily streamflow observations from USGS NWIS (2018-10-01 to 2024-09-30)...")
    sites = {
        "upper_provo_10154200": "10154200",      # Reach 0
        "american_fork_10164500": "10164500",    # Reach 2
        "hobble_creek_10153100": "10153100",     # Reach 3
        "spanish_fork_10150500": "10150500",     # Reach 4
    }

    dates = pd.date_range("2018-10-01", "2024-09-30", freq="D").strftime("%Y-%m-%d").tolist()
    df = pd.DataFrame({"date": dates})

    for col_name, site_id in sites.items():
        url = (
            f"https://waterservices.usgs.gov/nwis/dv/?format=json&sites={site_id}"
            f"&startDT=2018-10-01&endDT=2024-09-30&statCd=00003&parameterCd=00060"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "drip-hydrology-utah"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        series = data["value"]["timeSeries"]
        flow_dict = {}
        if series:
            for item in series[0]["values"][0]["value"]:
                dt = item["dateTime"].split("T")[0]
                val = item["value"]
                if val != "-999999":
                    try:
                        flow_dict[dt] = float(val) * 0.0283168  # cfs to m3/s
                    except ValueError:
                        pass
        df[col_name] = df["date"].map(flow_dict)
        valid_cnt = df[col_name].notna().sum()
        mean_q = df[col_name].mean()
        print(f"    - {col_name} (USGS {site_id}): {valid_cnt} days, Mean Q = {mean_q:.2f} m³/s")

    df.to_csv(csv_out, index=False)
    print(f"  • Saved observations to {csv_out}")
    return csv_out


def main():
    print("=" * 80)
    print("🏔️  drip: Utah, Provo, and Spanish Fork 1 km Grid Setup")
    print("Domain: Lat [39.75, 40.75], Lon [-112.25, -110.85] (111 x 120 pixels, 1 km resolution)")
    print("Period: WY 2019-2024 (2,192 daily timesteps)")
    print("=" * 80)

    # 1. 3DEP DEM & Slope
    fetch_usgs_3dep_elevation()

    # 2. NHDPlus Hydrography & Reach DAG
    fetch_nhdplus_hydrography()

    # 3. GridMET NetCDF Forcings
    fetch_gridmet_forcings()

    # 4. USGS NWIS Streamflow Observations
    fetch_usgs_observations()

    print("\n✅ All 1 km spatial rasters, GridMET NetCDF forcings, and USGS observations ready!")


if __name__ == "__main__":
    main()

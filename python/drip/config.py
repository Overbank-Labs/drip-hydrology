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

"""Declarative configuration loader and pipeline runner for drip hydrology models.

Supports TOML/JSON configs to dynamically build, calibrate, and run lumped
or distributed models from local files (CSV, GeoJSON, NetCDF), synthetic
design storms, or web services (USGS NWIS, Open-Meteo, EPA NHDPlus).
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import re
import sys
from typing import Any
import urllib.parse
import urllib.request
import numpy as np

import drip
from drip._drip import Model, ModelConfig, SCHEMA_VERSION
from drip.ai import design_model
from drip.calibration import calibrate
from drip.metrics import diagnose

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    try:
        import tomli as tomllib  # type: ignore
    except ModuleNotFoundError:
        tomllib = None  # type: ignore


# -----------------------------------------------------------------------------
# 1. Config Ingestion & Path Resolution
# -----------------------------------------------------------------------------

def _validate_config_schema_version(cfg: dict[str, Any]) -> dict[str, Any]:
    if "schema_version" in cfg:
        ver = int(cfg["schema_version"])
        if ver < 1 or ver > SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported config schema_version {ver} (supported: 1..={SCHEMA_VERSION})"
            )
    return cfg


def load_config(
    source: str | Path | dict,
    allowed_root: Path | None = None,
) -> tuple[dict[str, Any], Path | None]:
    """Load configuration from a file path, raw string, or dictionary."""
    if isinstance(source, dict):
        return _validate_config_schema_version(dict(source)), None

    is_existing = isinstance(source, (str, Path)) and os.path.exists(str(source))
    if is_existing:
        path = _resolve_path(source, None, allowed_root=allowed_root)
        assert path is not None
        base_dir = path.parent.resolve()
        content = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".json":
            return _validate_config_schema_version(json.loads(content)), base_dir
        if tomllib is None:
            raise ImportError("tomllib (Python 3.11+) or tomli is required to parse TOML configuration files.")
        return _validate_config_schema_version(tomllib.loads(content)), base_dir

    # Treat string as raw TOML or JSON content
    text = str(source).strip()
    if text.startswith("{"):
        return _validate_config_schema_version(json.loads(text)), None
    if tomllib is None:
        raise ImportError("tomllib (Python 3.11+) or tomli is required to parse TOML configuration files.")
    return _validate_config_schema_version(tomllib.loads(text)), None


def _resolve_path(
    rel_path: str | Path | None,
    base_dir: Path | None,
    allowed_root: Path | None = None,
) -> Path | None:
    if rel_path is None:
        return None
    p = Path(rel_path)
    if p.is_absolute() or base_dir is None:
        resolved = p.resolve()
    else:
        resolved = (base_dir / p).resolve()
    if allowed_root is not None:
        root_resolved = Path(allowed_root).resolve()
        if not resolved.is_relative_to(root_resolved):
            raise PermissionError(
                f"Access denied: resolved path '{resolved}' escapes allowed workspace root '{root_resolved}'"
            )
    return resolved


# -----------------------------------------------------------------------------
# 2. Web Service Connectors (USGS NWIS, Open-Meteo, EPA NHDPlus)
# -----------------------------------------------------------------------------

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_USGS_SITE_RE = re.compile(r"^\d{5,15}$")
_HUC_RE = re.compile(r"^\d{2,12}$")


def _validate_iso_date(label: str, val: str) -> str:
    if not _ISO_DATE_RE.fullmatch(val):
        raise ValueError(f"Invalid {label} '{val}': expected YYYY-MM-DD")
    return val


def fetch_usgs_flow(site_id: str, start_date: str, end_date: str) -> dict[str, float]:
    """Fetch daily mean streamflow from USGS NWIS and convert cfs to m³/s."""
    site_clean = str(site_id).strip()
    if not _USGS_SITE_RE.fullmatch(site_clean):
        raise ValueError(f"Invalid USGS site_id '{site_id}': expected 5-15 digits")
    start_clean = _validate_iso_date("start_date", str(start_date).strip())
    end_clean = _validate_iso_date("end_date", str(end_date).strip())
    query = urllib.parse.urlencode({
        "format": "json",
        "sites": site_clean,
        "startDT": start_clean,
        "endDT": end_clean,
        "statCd": "00003",
        "parameterCd": "00060",
    })
    url = f"https://waterservices.usgs.gov/nwis/dv/?{query}"
    req = urllib.request.Request(url, headers={"User-Agent": "drip-hydrology-config"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    series = data["value"]["timeSeries"]
    if not series:
        return {}
    values = series[0]["values"][0]["value"]
    flow_by_date = {}
    for entry in values:
        dt = entry["dateTime"].split("T")[0]
        cfs_str = entry["value"]
        if cfs_str != "-999999":
            try:
                flow_by_date[dt] = float(cfs_str) * 0.0283168  # cfs to m³/s
            except ValueError:
                continue
    return flow_by_date


def fetch_openmeteo_weather(
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
    timezone: str = "UTC",
) -> dict[str, Any]:
    """Fetch daily weather forcings from Open-Meteo Archive API."""
    lat_f = float(lat)
    lon_f = float(lon)
    if not (-90.0 <= lat_f <= 90.0) or not (-180.0 <= lon_f <= 180.0):
        raise ValueError(f"Invalid coordinates lat={lat_f}, lon={lon_f}")
    start_clean = _validate_iso_date("start_date", str(start_date).strip())
    end_clean = _validate_iso_date("end_date", str(end_date).strip())
    query = urllib.parse.urlencode({
        "latitude": f"{lat_f:.6f}",
        "longitude": f"{lon_f:.6f}",
        "start_date": start_clean,
        "end_date": end_clean,
        "daily": "precipitation_sum,temperature_2m_mean,temperature_2m_max,temperature_2m_min,shortwave_radiation_sum",
        "timezone": str(timezone),
    })
    url = f"https://archive-api.open-meteo.com/v1/archive?{query}"
    req = urllib.request.Request(url, headers={"User-Agent": "drip-hydrology-config"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["daily"]


def fetch_nhdplus_hydrography(huc: str) -> tuple[list[dict], list[dict]]:
    """Query EPA NHDPlus REST service for HUC-12 catchments and stream flowlines."""
    huc_clean = str(huc).strip()
    if not _HUC_RE.fullmatch(huc_clean):
        raise ValueError(f"Invalid HUC identifier '{huc}': expected 2-12 numeric digits")
    base_url = "https://watersgeo.epa.gov/arcgis/rest/services/NHDPlus/NHDPlus/MapServer"

    # 1. Catchments
    where_sub = f"huc_12 LIKE '{huc_clean}%'" if len(huc_clean) < 12 else f"huc_12 = '{huc_clean}'"
    sub_url = f"{base_url}/7/query?" + urllib.parse.urlencode({
        "where": where_sub,
        "outFields": "huc_12,hu_12_name,area_sqkm",
        "f": "geojson",
        "outSR": "4326",
    })
    req_sub = urllib.request.Request(sub_url, headers={"User-Agent": "drip-hydrology-config"})
    with urllib.request.urlopen(req_sub, timeout=30) as resp:
        sub_geojson = json.loads(resp.read().decode("utf-8"))

    # 2. Flowlines
    reach_prefix = huc_clean[:8] if len(huc_clean) >= 8 else huc_clean
    flow_url = f"{base_url}/2/query?" + urllib.parse.urlencode({
        "where": f"reachcode LIKE '{reach_prefix}%'",
        "outFields": "gnis_name,lengthkm,slope,comid,fromnode,tonode,reachcode,streamorder",
        "f": "geojson",
        "outSR": "4326",
    })
    req_flow = urllib.request.Request(flow_url, headers={"User-Agent": "drip-hydrology-config"})
    with urllib.request.urlopen(req_flow, timeout=30) as resp:
        flow_geojson = json.loads(resp.read().decode("utf-8"))

    subbasins = _parse_subbasins_geojson(sub_geojson)
    reaches = _parse_reaches_geojson(flow_geojson)
    return subbasins, reaches


# -----------------------------------------------------------------------------
# 3. Domain & Topology Parsing (CSV / GeoJSON / Tables)
# -----------------------------------------------------------------------------

def _parse_subbasins_geojson(data: dict) -> list[dict]:
    features = data.get("features", [])
    subbasins = []
    for i, feat in enumerate(features):
        p = feat.get("properties", {})
        area_km2 = float(p.get("area_km2", p.get("area_sqkm", p.get("area", 1.0))))
        reach_idx = int(p.get("reach_idx", i))
        name = str(p.get("name", p.get("hu_12_name", p.get("huc_12", f"Subbasin_{i}"))))

        sb: dict[str, Any] = {
            "name": name,
            "area_km2": area_km2,
            "reach_idx": reach_idx,
        }
        # Pass through extra numeric parameters and check for wide lc_* columns
        land_covers = []
        for k, v in p.items():
            if k.startswith("lc_"):
                lc_type = k[3:]
                try:
                    frac = float(v)
                    if frac > 0.0:
                        land_covers.append({"type": lc_type, "fraction": frac})
                except (ValueError, TypeError):
                    pass
            elif k not in ["area_km2", "area_sqkm", "reach_idx", "name", "hu_12_name"]:
                try:
                    sb[k] = float(v)
                except (ValueError, TypeError):
                    pass

        if land_covers:
            sb["land_covers"] = land_covers
        subbasins.append(sb)
    return subbasins


def _parse_reaches_geojson(data: dict) -> list[dict]:
    features = data.get("features", [])
    reaches = []
    node_to_reach: dict[Any, int] = {}

    for i, feat in enumerate(features):
        p = feat.get("properties", {})
        r_idx = int(p.get("reach_idx", i))
        length_km = float(p.get("length_km", p.get("lengthkm", 5.0)))
        slope = float(p.get("slope", 0.001))
        width_m = float(p.get("width_m", p.get("bottom_width_m", 15.0)))
        name = str(p.get("name", p.get("gnis_name", f"Reach_{r_idx}")))

        r: dict[str, Any] = {
            "reach_idx": r_idx,
            "name": name,
            "length_km": length_km,
            "slope": slope,
            "width_m": width_m,
            "fromnode": p.get("fromnode"),
            "tonode": p.get("tonode"),
        }
        if "downstream" in p and p["downstream"] is not None and str(p["downstream"]).strip() != "":
            try:
                r["downstream"] = int(p["downstream"])
            except ValueError:
                r["downstream"] = None

        if p.get("fromnode") is not None:
            node_to_reach[p["fromnode"]] = r_idx

        # Pass through optional parameters (routing, diversion, etc.)
        for k in ["routing", "diversion_target", "diversion_threshold_m3_s", "diversion_fraction"]:
            if k in p:
                r[k] = p[k]

        reaches.append(r)

    # Infer downstream reach connectivity from tonode -> fromnode if not explicitly set
    for r in reaches:
        if "downstream" not in r:
            tonode = r.get("tonode")
            if tonode is not None and tonode in node_to_reach:
                ds_idx = node_to_reach[tonode]
                r["downstream"] = ds_idx if ds_idx != r["reach_idx"] else None
            else:
                r["downstream"] = None

    return reaches


def _parse_csv_table(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for r in reader:
            parsed: dict[str, Any] = {}
            for k, v in r.items():
                if k is None or v is None:
                    continue
                k_clean = k.strip()
                v_clean = v.strip()
                if v_clean == "" or v_clean.lower() == "none" or v_clean.lower() == "null":
                    parsed[k_clean] = None
                    continue
                try:
                    if "." in v_clean:
                        parsed[k_clean] = float(v_clean)
                    else:
                        parsed[k_clean] = int(v_clean)
                except ValueError:
                    parsed[k_clean] = v_clean
            rows.append(parsed)
    return rows


def resolve_domain(
    cfg: dict[str, Any],
    base_dir: Path | None,
    allowed_root: Path | None = None,
    allow_network: bool = True,
) -> tuple[list[dict] | None, list[dict] | None, list[dict] | None]:
    """Resolve subbasins, reaches, and lateral connections from config sources."""
    domain_sec = cfg.get("domain", {})

    # Case A: Explicit inline subbasins & reaches
    subbasins = cfg.get("subbasins") or domain_sec.get("subbasins")
    reaches = cfg.get("reaches") or domain_sec.get("reaches")
    lateral = cfg.get("lateral_connections") or domain_sec.get("lateral_connections")

    # Case B: REST NHDPlus extraction
    if domain_sec.get("source") == "nhdplus" and "huc" in domain_sec:
        if not allow_network:
            raise PermissionError("Network access is disabled for NHDPlus hydrography fetching")
        subbasins, reaches = fetch_nhdplus_hydrography(str(domain_sec["huc"]))

    # Case C: External Subbasins / Reaches Files
    if "subbasins_file" in domain_sec:
        sub_path = _resolve_path(domain_sec["subbasins_file"], base_dir, allowed_root=allowed_root)
        if sub_path and sub_path.exists():
            if sub_path.suffix.lower() in [".geojson", ".json"]:
                with open(sub_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    subbasins = data if isinstance(data, list) else _parse_subbasins_geojson(data)
            else:
                subbasins = _parse_csv_table(sub_path)

    if "reaches_file" in domain_sec:
        reach_path = _resolve_path(domain_sec["reaches_file"], base_dir, allowed_root=allowed_root)
        if reach_path and reach_path.exists():
            if reach_path.suffix.lower() in [".geojson", ".json"]:
                with open(reach_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    reaches = data if isinstance(data, list) else _parse_reaches_geojson(data)
            else:
                reaches = _parse_csv_table(reach_path)

    if subbasins is None and reaches is None:
        # Lumped catchment model
        return None, None, None

    # Unpack wide lc_* columns in subbasins CSV if present
    subbasins = subbasins or []
    for sb in subbasins:
        if "land_covers" not in sb:
            land_covers = []
            for k in list(sb.keys()):
                if k.startswith("lc_"):
                    lc_type = k[3:]
                    frac = float(sb[k]) if sb[k] is not None else 0.0
                    if frac > 0.0:
                        land_covers.append({"type": lc_type, "fraction": frac})
            if land_covers:
                sb["land_covers"] = land_covers

    # Join optional separate land_covers_file
    if "land_covers_file" in domain_sec:
        lc_path = _resolve_path(domain_sec["land_covers_file"], base_dir, allowed_root=allowed_root)
        if lc_path and lc_path.exists():
            lc_rows = _parse_csv_table(lc_path)
            lc_by_reach: dict[int, list[dict]] = {}
            for row in lc_rows:
                r_idx = int(row.get("reach_idx", row.get("subbasin", 0)))
                t_type = str(row.get("type", row.get("land_cover", "grassland")))
                frac = float(row.get("fraction", 1.0))
                tile = {"type": t_type, "fraction": frac}
                for k, v in row.items():
                    if k not in ["reach_idx", "subbasin", "type", "land_cover", "fraction"] and isinstance(v, (int, float)):
                        tile[k] = v
                lc_by_reach.setdefault(r_idx, []).append(tile)
            for sb in subbasins:
                r_idx = int(sb.get("reach_idx", 0))
                if r_idx in lc_by_reach:
                    sb["land_covers"] = lc_by_reach[r_idx]

    # Join optional separate elevation_bands_file
    if "elevation_bands_file" in domain_sec:
        eb_path = _resolve_path(domain_sec["elevation_bands_file"], base_dir, allowed_root=allowed_root)
        if eb_path and eb_path.exists():
            eb_rows = _parse_csv_table(eb_path)
            eb_by_reach: dict[int, list[dict]] = {}
            for row in eb_rows:
                r_idx = int(row.get("reach_idx", row.get("subbasin", 0)))
                elev = float(row.get("elevation_m", row.get("elevation", 500.0)))
                frac = float(row.get("fraction", 1.0))
                eb_by_reach.setdefault(r_idx, []).append({"elevation_m": elev, "fraction": frac})
            for sb in subbasins:
                r_idx = int(sb.get("reach_idx", 0))
                if r_idx in eb_by_reach:
                    sb["elevation_bands"] = eb_by_reach[r_idx]

    return subbasins, reaches or [], lateral


# -----------------------------------------------------------------------------
# 4. Forcings & Observations Loaders
# -----------------------------------------------------------------------------

def load_forcings(
    cfg: dict[str, Any],
    base_dir: Path | None,
    allowed_root: Path | None = None,
    allow_network: bool = True,
) -> dict[str, Any]:
    """Load weather forcings series according to config [forcings] section."""
    f_sec = cfg.get("forcings", {})
    source = str(f_sec.get("source", "csv")).lower()

    if source == "design_storm":
        depth = float(f_sec.get("total_depth_mm", 50.0))
        duration = float(f_sec.get("duration_hours", 24.0))
        dt_seconds = float(f_sec.get("dt_seconds", cfg.get("physics", {}).get("dt_seconds", 3600.0)))
        storm_type = str(f_sec.get("storm_type", "scs_type_ii"))
        precip = drip.design_storm(depth, duration, dt_seconds, storm_type)
        temp_val = float(f_sec.get("temp_c", 18.0))
        temp = np.full_like(precip, temp_val)
        return {
            "precip_mm": precip,
            "temp_c": temp,
            "temp_min": None,
            "temp_max": None,
            "solar_rad": None,
            "vapor_press": None,
            "wind_speed": None,
            "pet": None,
            "months": None,
            "dates": None,
        }

    if source == "openmeteo":
        if not allow_network:
            raise PermissionError("Network access is disabled for Open-Meteo weather fetching")
        lat = float(f_sec["lat"])
        lon = float(f_sec["lon"])
        start = str(f_sec["start_date"])
        end = str(f_sec["end_date"])
        tz = str(f_sec.get("timezone", "UTC"))
        weather = fetch_openmeteo_weather(lat, lon, start, end, tz)
        precip = np.array(weather["precipitation_sum"], dtype=np.float64)
        temp = np.array(weather["temperature_2m_mean"], dtype=np.float64)
        temp_min = (
            np.array(weather["temperature_2m_min"], dtype=np.float64)
            if "temperature_2m_min" in weather
            else None
        )
        temp_max = (
            np.array(weather["temperature_2m_max"], dtype=np.float64)
            if "temperature_2m_max" in weather
            else None
        )
        solar = np.array(weather["shortwave_radiation_sum"], dtype=np.float64) * 1e6 / 86400.0
        dates = list(weather["time"])
        months = np.array([int(d.split("-")[1]) for d in dates], dtype=np.uint8)
        return {
            "precip_mm": precip,
            "temp_c": temp,
            "temp_min": temp_min,
            "temp_max": temp_max,
            "solar_rad": solar,
            "vapor_press": None,
            "wind_speed": None,
            "pet": None,
            "months": months,
            "dates": dates,
        }

    if source == "netcdf":
        try:
            import xarray as xr
        except ImportError:
            raise ImportError("xarray is required to read NetCDF forcings. Install with `pip install xarray`.")
        nc_path = _resolve_path(f_sec.get("path"), base_dir, allowed_root=allowed_root)
        if not nc_path or not nc_path.exists():
            hint = ""
            if nc_path and "utah_basin" in str(nc_path):
                hint = " Run 'python examples/setup_utah_basin_1km.py' to download and generate the Utah Basin dataset."
            raise FileNotFoundError(f"NetCDF forcing file not found: {nc_path}.{hint}")
        ds = xr.open_dataset(nc_path)

        var_map = f_sec.get("variables", {})
        p_var = var_map.get("precip_mm", "precip_mm" if "precip_mm" in ds else "tp")
        t_var = var_map.get("temp_c", "temp_c" if "temp_c" in ds else "t2m")

        p_data = ds[p_var]
        t_data = ds[t_var]
        p_units = str(p_data.attrs.get("units", "")).strip().lower()
        t_units = str(t_data.attrs.get("units", "")).strip().lower()

        # Spatial aggregation if 2D/3D (latitude/longitude) unless spatial/gridded
        is_grid_domain = cfg.get("domain", {}).get("type") == "grid" or "shape" in cfg.get("domain", {})
        keep_spatial = bool(f_sec.get("spatial", is_grid_domain))

        spatial_dims = [d for d in p_data.dims if d not in ["time", "timestep", "date"]]
        if spatial_dims and not keep_spatial:
            p_data = p_data.mean(dim=spatial_dims)
            t_data = t_data.mean(dim=spatial_dims)

        p_arr = np.asarray(p_data.values, dtype=np.float64)
        t_arr = np.asarray(t_data.values, dtype=np.float64)
        # Unit conversion driven by CF/NetCDF metadata (avoids scaling dry-season mm data by 1000x)
        if p_units in {"m", "meter", "meters", "m/day", "m/d", "m d-1"} or (
            p_units == "" and p_var == "tp" and np.nanmax(p_arr) < 1.0
        ):
            p_arr *= 1000.0
        if t_units in {"k", "kelvin", "degk"} or (t_units == "" and np.nanmean(t_arr) > 200.0):
            t_arr -= 273.15

        dates = None
        if "time" in ds:
            dates = [str(t)[:10] for t in ds["time"].values]

        def _extract_var(names: list[str]) -> np.ndarray | None:
            for name in names:
                v = var_map.get(name, name)
                if v in ds:
                    d = ds[v]
                    if spatial_dims and not keep_spatial:
                        d = d.mean(dim=spatial_dims)
                    return np.asarray(d.values, dtype=np.float64)
            return None

        solar_arr = _extract_var(["solar_rad", "srad", "shortwave_radiation_sum", "ssrd"])
        vp_arr = _extract_var(["vapor_press", "vpd", "sph", "vapor_pressure_kpa"])
        ws_arr = _extract_var(["wind_speed", "vs", "wind", "wind_speed_m_s", "si10"])
        pet_arr = _extract_var(["pet", "pet_mm", "potential_evapotranspiration"])
        tmin_arr = _extract_var(["temp_min", "tmin", "tmmn", "temp_min_c"])
        tmax_arr = _extract_var(["temp_max", "tmax", "tmmx", "temp_max_c"])
        if tmin_arr is not None and np.nanmean(tmin_arr) > 200.0:
            tmin_arr = tmin_arr - 273.15
        if tmax_arr is not None and np.nanmean(tmax_arr) > 200.0:
            tmax_arr = tmax_arr - 273.15

        months_arr = None
        if dates:
            try:
                months_arr = np.array([int(d.split("-")[1]) for d in dates], dtype=np.uint8)
            except Exception:
                pass

        return {
            "precip_mm": p_arr,
            "temp_c": t_arr,
            "temp_min": tmin_arr,
            "temp_max": tmax_arr,
            "solar_rad": solar_arr,
            "vapor_press": vp_arr,
            "wind_speed": ws_arr,
            "pet": pet_arr,
            "months": months_arr,
            "dates": dates,
        }

    # Default CSV source
    csv_path = _resolve_path(f_sec.get("path"), base_dir, allowed_root=allowed_root)
    if not csv_path or not csv_path.exists():
        hint = ""
        if csv_path and "utah_basin" in str(csv_path):
            hint = " Run 'python examples/setup_utah_basin_1km.py' to download and generate the Utah Basin dataset."
        raise FileNotFoundError(f"Forcing CSV file not found: {csv_path}.{hint}")

    col_map = f_sec.get("columns", {})
    p_col = col_map.get("precip_mm", "precip_mm")
    t_col = col_map.get("temp_c", "temp_c")
    tmin_col = col_map.get("temp_min", "temp_min_c")
    tmax_col = col_map.get("temp_max", "temp_max_c")
    s_col = col_map.get("solar_rad", "solar_rad")
    date_col = col_map.get("date", "date")

    rows = _parse_csv_table(csv_path)
    p_list, t_list, tmin_list, tmax_list, s_list, d_list, m_list = [], [], [], [], [], [], []

    for r in rows:
        # Match case-insensitively if exact key not present
        r_lower = {k.lower(): v for k, v in r.items() if k}
        p_val = r.get(p_col, r_lower.get(p_col.lower(), r_lower.get("prcp", r_lower.get("precipitation", 0.0))))
        t_val = r.get(t_col, r_lower.get(t_col.lower(), r_lower.get("temp", r_lower.get("temperature", 15.0))))
        tmin_val = r.get(tmin_col, r_lower.get(tmin_col.lower(), r_lower.get("tmin", None)))
        tmax_val = r.get(tmax_col, r_lower.get(tmax_col.lower(), r_lower.get("tmax", None)))
        s_val = r.get(s_col, r_lower.get(s_col.lower(), None))
        d_val = r.get(date_col, r_lower.get(date_col.lower(), None))

        p_list.append(float(p_val or 0.0))
        t_list.append(float(t_val or 0.0))
        if tmin_val is not None:
            tmin_list.append(float(tmin_val))
        if tmax_val is not None:
            tmax_list.append(float(tmax_val))
        if s_val is not None:
            s_list.append(float(s_val))
        if d_val is not None:
            d_str = str(d_val).split("T")[0]
            d_list.append(d_str)
            try:
                m_list.append(int(d_str.split("-")[1]))
            except (IndexError, ValueError):
                pass

    return {
        "precip_mm": np.array(p_list, dtype=np.float64),
        "temp_c": np.array(t_list, dtype=np.float64),
        "temp_min": np.array(tmin_list, dtype=np.float64) if len(tmin_list) == len(p_list) else None,
        "temp_max": np.array(tmax_list, dtype=np.float64) if len(tmax_list) == len(p_list) else None,
        "solar_rad": np.array(s_list, dtype=np.float64) if len(s_list) == len(p_list) else None,
        "vapor_press": None,
        "wind_speed": None,
        "pet": None,
        "months": np.array(m_list, dtype=np.uint8) if len(m_list) == len(p_list) else None,
        "dates": d_list if len(d_list) == len(p_list) else None,
    }


def load_observations(
    cfg: dict[str, Any],
    base_dir: Path | None,
    forcing_dates: list[str] | None = None,
    allowed_root: Path | None = None,
    allow_network: bool = True,
) -> np.ndarray | None:
    """Load streamflow observations series from USGS NWIS or CSV."""
    obs_sec = cfg.get("observations")
    if not obs_sec:
        return None

    source = str(obs_sec.get("source", "csv")).lower()

    if source == "usgs":
        if not allow_network:
            raise PermissionError("Network access is disabled for USGS streamflow fetching")
        site_id = str(obs_sec["site_id"])
        start = str(obs_sec["start_date"])
        end = str(obs_sec["end_date"])
        obs_dict = fetch_usgs_flow(site_id, start, end)
        if forcing_dates:
            return np.array([obs_dict.get(d, np.nan) for d in forcing_dates], dtype=np.float64)
        return np.array(list(obs_dict.values()), dtype=np.float64)

    # CSV source
    csv_path = _resolve_path(obs_sec.get("path"), base_dir, allowed_root=allowed_root)
    if not csv_path or not csv_path.exists():
        return None

    flow_col = obs_sec.get("flow_column", "streamflow_m3_s")
    date_col = obs_sec.get("date_column", "date")

    rows = _parse_csv_table(csv_path)
    obs_dict = {}
    obs_list = []

    for r in rows:
        r_lower = {k.lower(): v for k, v in r.items() if k}
        f_val = r.get(flow_col, r_lower.get(flow_col.lower(), r_lower.get("flow", r_lower.get("discharge", np.nan))))
        d_val = r.get(date_col, r_lower.get(date_col.lower(), None))
        try:
            val_f = float(f_val) if f_val is not None else np.nan
        except (ValueError, TypeError):
            val_f = np.nan

        obs_list.append(val_f)
        if d_val is not None:
            obs_dict[str(d_val).split("T")[0]] = val_f

    if forcing_dates and obs_dict:
        return np.array([obs_dict.get(d, np.nan) for d in forcing_dates], dtype=np.float64)
    return np.array(obs_list, dtype=np.float64)


# -----------------------------------------------------------------------------
# 5. Model Builder
# -----------------------------------------------------------------------------

def build_from_config(
    config_or_path: str | Path | dict[str, Any],
    base_dir: Path | None = None,
    allowed_root: Path | None = None,
    allow_network: bool = True,
) -> Model:
    """Build and parameterize a drip Model instance from configuration."""
    if isinstance(config_or_path, dict):
        cfg = dict(config_or_path)
        base_dir = base_dir or cfg.get("_base_dir")
    else:
        cfg, file_base_dir = load_config(config_or_path, allowed_root=allowed_root)
        base_dir = base_dir or file_base_dir

    # 1. Physics configuration
    preset = cfg.get("preset")
    ai_desc = cfg.get("ai_description")
    phys_overrides = cfg.get("physics", {})
    effective_preset: str | None = str(preset) if preset else None

    if ai_desc:
        model_cfg, _ = design_model(ai_desc)
    elif effective_preset:
        model_cfg = ModelConfig.from_preset(effective_preset)
    else:
        effective_preset = "vic"
        model_cfg = ModelConfig.from_preset("vic")

    # Apply explicit [physics] overrides
    if phys_overrides:
        d = model_cfg.to_dict()
        for k, v in phys_overrides.items():
            if k in d:
                d[k] = v
        dt = float(phys_overrides.get("dt_seconds", d.get("dt_seconds", 86400.0)))
        d.pop("dt_seconds", None)
        model_cfg = ModelConfig(**d, dt_seconds=dt)

    # 2. Land cover profiles
    custom_profiles = cfg.get("land_cover_profiles")

    # 3. Parameters
    params = dict(cfg.get("params", {}))
    if "params_file" in params:
        p_path = _resolve_path(params.pop("params_file"), base_dir, allowed_root=allowed_root)
        if p_path and p_path.exists():
            if p_path.suffix.lower() == ".json":
                with open(p_path, "r", encoding="utf-8") as f:
                    params.update(json.load(f))
            else:
                for row in _parse_csv_table(p_path):
                    if "parameter" in row and "value" in row:
                        params[str(row["parameter"])] = float(row["value"])

    # 4. Domain & Network Topology
    domain_sec = cfg.get("domain", {})
    if domain_sec.get("type") == "grid" or "shape" in domain_sec:
        shape_list = domain_sec.get("shape", [10, 10])
        shape = (int(shape_list[0]), int(shape_list[1]))
        dx_m = float(domain_sec.get("dx_m", 1000.0))
        dy_m = float(domain_sec.get("dy_m", 1000.0))
        lateral_gw = bool(domain_sec.get("lateral_gw", False))

        def _load_grid(key: str) -> np.ndarray | None:
            if key not in domain_sec:
                return None
            val = domain_sec[key]
            if isinstance(val, list):
                return np.array(val, dtype=np.float64)
            p = _resolve_path(val, base_dir, allowed_root=allowed_root)
            if p:
                if not p.exists():
                    hint = ""
                    if "data/" in str(p) or "utah_basin" in str(p):
                        hint = " Run 'python examples/setup_utah_basin_1km.py' to generate the dataset."
                    raise FileNotFoundError(f"Grid file '{key}' not found at: {p}.{hint}")
                if p.suffix.lower() == ".npy":
                    try:
                        return np.load(p, allow_pickle=False)
                    except ValueError as exc:
                        raise ValueError(
                            f"Refusing to load pickled Python objects from '{p}'. "
                            "Save grid files with numeric or fixed-width Unicode dtypes."
                        ) from exc
                elif p.suffix.lower() in [".csv", ".txt"]:
                    return np.loadtxt(p, delimiter=",")
            return None

        mask = _load_grid("mask_file")
        if mask is None:
            mask = _load_grid("mask")
        elev = _load_grid("elevation_file")
        if elev is None:
            elev = _load_grid("elevation_m")
        slope = _load_grid("slope_file")
        if slope is None:
            slope = _load_grid("slope")
        flow_dir = _load_grid("flow_dir_file")
        if flow_dir is None:
            flow_dir = _load_grid("flow_dir")
        lc = _load_grid("land_cover_file")
        if lc is None:
            lc = _load_grid("land_cover")
        cell_to_reach = _load_grid("cell_to_reach_file")
        if cell_to_reach is None:
            cell_to_reach = _load_grid("cell_to_reach")

        reaches = None
        if "reaches_file" in domain_sec:
            reach_path = _resolve_path(domain_sec["reaches_file"], base_dir, allowed_root=allowed_root)
            if reach_path and reach_path.exists():
                if reach_path.suffix.lower() in [".geojson", ".json"]:
                    with open(reach_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        reaches = data if isinstance(data, list) else _parse_reaches_geojson(data)
                else:
                    reaches = _parse_csv_table(reach_path)
        elif "reaches" in domain_sec:
            reaches = domain_sec["reaches"]

        ds_reaches = [r.get("downstream") for r in reaches] if reaches else None
        r_lens = [float(r.get("length_m", r.get("length_km", 5.0) * 1000.0)) for r in reaches] if reaches else None
        r_widths = [float(r.get("width_m", 15.0)) for r in reaches] if reaches else None
        r_slopes = [float(r.get("slope", 0.001)) for r in reaches] if reaches else None

        model = drip.create_grid_model(
            shape=shape,
            dx_m=dx_m,
            dy_m=dy_m,
            config=model_cfg,
            preset=effective_preset,
            mask=mask,
            elevation_m=elev,
            slope=slope,
            flow_dir=flow_dir,
            land_cover=lc,
            lateral_gw=lateral_gw,
            custom_profiles=custom_profiles,
            cell_to_reach=cell_to_reach,
            downstream_reaches=ds_reaches,
            reach_lengths_m=r_lens,
            reach_widths_m=r_widths,
            reach_slopes=r_slopes,
        )
        for k, v in params.items():
            if isinstance(v, (int, float)):
                model.set_param(k, float(v))
        return model

    subbasins, reaches, lateral = resolve_domain(
        cfg, base_dir, allowed_root=allowed_root, allow_network=allow_network
    )

    if subbasins is None:
        # Lumped catchment model: preserve canonical preset soil layering and initial states
        if effective_preset is not None:
            model = Model.from_preset(effective_preset, config=model_cfg)
        else:
            model = Model(model_cfg)
        for k, v in params.items():
            if isinstance(v, (int, float)):
                model.set_param(k, float(v))
        return model

    # Distributed watershed model
    model = drip.create_distributed_model(
        config=model_cfg,
        subbasins=subbasins,
        reaches=reaches,
        lateral_connections=lateral,
        params=params,
        preset=effective_preset,
        custom_profiles=custom_profiles,
    )
    return model


# -----------------------------------------------------------------------------
# 6. Pipeline Runner (Run, Calibrate, Export)
# -----------------------------------------------------------------------------

def run_from_config(
    config_or_path: str | Path | dict[str, Any],
    allowed_root: Path | None = None,
    allow_network: bool = True,
    allow_file_writes: bool = True,
) -> dict[str, Any]:
    """Execute complete simulation or calibration workflow defined in config."""
    cfg, base_dir = load_config(config_or_path, allowed_root=allowed_root)

    model = build_from_config(
        cfg, base_dir=base_dir, allowed_root=allowed_root, allow_network=allow_network
    )
    forcings = load_forcings(
        cfg, base_dir, allowed_root=allowed_root, allow_network=allow_network
    )
    obs = load_observations(
        cfg,
        base_dir,
        forcing_dates=forcings.get("dates"),
        allowed_root=allowed_root,
        allow_network=allow_network,
    )

    p = forcings["precip_mm"]
    t = forcings["temp_c"]
    solar = forcings.get("solar_rad")
    calib_sec = cfg.get("calibration", {})
    sim_sec = cfg.get("simulation", {})
    sim_num_threads = (
        int(sim_sec["num_threads"]) if sim_sec.get("num_threads") is not None else None
    )
    best_params = None

    out_sec = cfg.get("output", {})
    obs_sec = cfg.get("observations", {})
    target_reach = obs_sec.get("reach_idx", out_sec.get("reach_idx")) if obs_sec or out_sec else None

    # Optional calibration loop
    if calib_sec.get("enabled", False) and obs is not None:
        bounds = calib_sec.get("bounds")
        if bounds is None and cfg.get("preset"):
            bounds = drip.presets().get(cfg["preset"], {}).get("calibration_bounds")
        # Ensure tuples for bounds
        clean_bounds = {k: (float(v[0]), float(v[1])) for k, v in bounds.items()} if bounds else None
        max_evals = int(calib_sec.get("max_evals", 150))
        metric = str(calib_sec.get("metric", "kge"))
        seed = int(calib_sec.get("seed", 42))

        workers = int(calib_sec.get("workers", 1))
        calib_threads = (
            int(calib_sec["num_threads"])
            if calib_sec.get("num_threads") is not None
            else sim_num_threads
        )

        best_params, _ = calibrate(
            model=model,
            precip_mm=p,
            temp_c=t,
            observed_flow=obs,
            solar_rad=solar,
            vapor_press=forcings.get("vapor_press"),
            wind_speed=forcings.get("wind_speed"),
            pet=forcings.get("pet"),
            months=forcings.get("months"),
            temp_min=forcings.get("temp_min"),
            temp_max=forcings.get("temp_max"),
            timestamps=forcings.get("dates"),
            parameter_bounds=clean_bounds,
            max_evals=max_evals,
            metric=metric,
            seed=seed,
            reach_idx=int(target_reach) if target_reach is not None else None,
            workers=workers,
            num_threads=calib_threads,
        )

    # Simulation run
    model.reset()
    if best_params:
        for k, v in best_params.items():
            model.set_param(k, v)

    results = model.run(
        precip_mm=p,
        temp_c=t,
        solar_rad=solar,
        vapor_press=forcings.get("vapor_press"),
        wind_speed=forcings.get("wind_speed"),
        pet=forcings.get("pet"),
        months=forcings.get("months"),
        temp_min=forcings.get("temp_min"),
        temp_max=forcings.get("temp_max"),
        timestamps=forcings.get("dates"),
        num_threads=sim_num_threads,
    )

    if target_reach is not None and "reach_streamflow_m3_s" in results:
        t_idx = int(target_reach)
        sim_q = results["reach_streamflow_m3_s"][:, t_idx]
    else:
        sim_q = results["streamflow_m3_s"]

    diagnostics = None
    if obs is not None and not np.all(np.isnan(obs)):
        diagnostics = diagnose(sim_q, obs)

    has_output_paths = any(out_sec.get(k) for k in ("streamflow_csv", "params_json", "diagnostics_json"))
    if has_output_paths and not allow_file_writes:
        raise PermissionError("File output writes are disabled in this execution context")

    if out_sec.get("streamflow_csv"):
        out_csv = _resolve_path(out_sec["streamflow_csv"], base_dir, allowed_root=allowed_root)
        if out_csv:
            out_csv.parent.mkdir(parents=True, exist_ok=True)
            with open(out_csv, "w", newline="", encoding="utf-8") as f:
                wtr = csv.writer(f)
                dates = forcings.get("dates")
                header = ["timestep"]
                if dates:
                    header.append("date")
                header.extend(["streamflow_m3_s", "mean_swe_mm", "mean_soil_moisture"])
                if obs is not None:
                    header.append("observed_m3_s")
                wtr.writerow(header)

                for idx, q_val in enumerate(sim_q):
                    row = [idx]
                    if dates:
                        row.append(dates[idx] if idx < len(dates) else "")
                    swe = results["mean_swe_mm"][idx] if idx < len(results["mean_swe_mm"]) else 0.0
                    sm = results["mean_soil_moisture"][idx] if idx < len(results["mean_soil_moisture"]) else 0.0
                    row.extend([f"{q_val:.4f}", f"{swe:.2f}", f"{sm:.4f}"])
                    if obs is not None:
                        o_val = obs[idx] if idx < len(obs) else np.nan
                        row.append(f"{o_val:.4f}" if not np.isnan(o_val) else "")
                    wtr.writerow(row)

    if out_sec.get("params_json") and best_params:
        out_json = _resolve_path(out_sec["params_json"], base_dir, allowed_root=allowed_root)
        if out_json:
            out_json.parent.mkdir(parents=True, exist_ok=True)
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(best_params, f, indent=2)

    if out_sec.get("diagnostics_json") and diagnostics:
        out_diag = _resolve_path(out_sec["diagnostics_json"], base_dir, allowed_root=allowed_root)
        if out_diag:
            out_diag.parent.mkdir(parents=True, exist_ok=True)
            with open(out_diag, "w", encoding="utf-8") as f:
                json.dump(diagnostics, f, indent=2)

    return {
        "model": model,
        "results": results,
        "forcings": forcings,
        "observations": obs,
        "calibrated_params": best_params,
        "diagnostics": diagnostics,
    }


# -----------------------------------------------------------------------------
# 7. CLI Runner
# -----------------------------------------------------------------------------

def main() -> None:
    """CLI entry point for running a drip model configuration."""
    if len(sys.argv) < 2 or sys.argv[1] in ["-h", "--help"]:
        print("Usage: drip <config.toml | config.json> [options]")
        print("       drip-run <config.toml | config.json>")
        print("\nOptions:")
        print("  -h, --help    Show this help message and exit")
        print("  -s, --schema  Print complete model catalog and parameter metadata as JSON")
        sys.exit(0)

    if sys.argv[1] in ["-s", "--schema"]:
        print(drip.schema())
        sys.exit(0)

    cfg_path = Path(sys.argv[1])
    if not cfg_path.exists():
        print(f"Error: Configuration file '{cfg_path}' does not exist.")
        sys.exit(1)

    print(f"🌊 drip: Executing simulation from {cfg_path}...")
    run_output = run_from_config(cfg_path)
    res = run_output["results"]
    diag = run_output["diagnostics"]
    bal = res["cumulative_balance_error_m3"]

    print("\nSimulation Complete:")
    print(f"  • Timesteps Simulated: {len(res['streamflow_m3_s'])}")
    print(f"  • Mean Streamflow:     {np.mean(res['streamflow_m3_s']):.2f} m³/s")
    print(f"  • Peak Streamflow:     {np.max(res['streamflow_m3_s']):.2f} m³/s")
    print(f"  • Cumulative Balance:  {bal:.6e} m³")

    if diag:
        m = diag["metrics"]
        print("\nDiagnostic Evaluation against Observations:")
        print(f"  • KGE:                 {m['kge']:.3f}")
        print(f"  • NSE:                 {m['nse']:.3f}")
        print(f"  • Pearson r:           {m['pearson_r']:.3f}")
        print(f"  • PBIAS:               {m['pbias_percent']:.1f}%")

    if run_output["calibrated_params"]:
        print(f"\nCalibrated Parameters: {run_output['calibrated_params']}")


if __name__ == "__main__":
    main()

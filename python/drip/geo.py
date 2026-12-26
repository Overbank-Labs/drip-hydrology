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

"""Optional geospatial & cloud-native I/O adapters (xarray, chunked Zarr, GeoTIFF, GeoParquet).

Requires the ``[geo]`` optional dependency extra (``uv pip install 'drip-hydrology[geo]'``).
Core drip remains strictly NumPy-only; this module wraps it with georeferenced coordinates
and memory-bounded chunked time streaming for large NetCDF/Zarr datasets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np

import drip


def _require_xarray() -> Any:
    try:
        import xarray as xr

        return xr
    except ImportError as exc:
        raise ImportError(
            "xarray is required for drip.geo functions. Install with: uv pip install 'drip-hydrology[geo]'"
        ) from exc


def _infer_grid_spacing_m(ds: Any, y_dim: str, x_dim: str) -> tuple[float, float]:
    """Infer (dx_m, dy_m) from dataset coordinates (handles projected meters or geographic degrees)."""
    if y_dim not in ds.coords or x_dim not in ds.coords:
        return 1000.0, 1000.0
    y_vals = np.asarray(ds.coords[y_dim].values, dtype=np.float64)
    x_vals = np.asarray(ds.coords[x_dim].values, dtype=np.float64)
    dy_raw = float(np.median(np.abs(np.diff(y_vals)))) if len(y_vals) > 1 else 1000.0
    dx_raw = float(np.median(np.abs(np.diff(x_vals)))) if len(x_vals) > 1 else 1000.0

    # Heuristic for geographic degrees (EPSG:4326): coordinates within [-90, 90] and spacing < 5 deg
    is_latlon = (
        y_dim.lower() in {"lat", "latitude"}
        or (np.nanmax(np.abs(y_vals)) <= 90.0 and dy_raw < 5.0 and dx_raw < 5.0)
    )
    if is_latlon:
        mean_lat_rad = np.deg2rad(float(np.nanmean(y_vals)))
        dy_m = dy_raw * 111_320.0
        dx_m = dx_raw * 111_320.0 * max(np.cos(mean_lat_rad), 0.1)
        return float(max(dx_m, 1.0)), float(max(dy_m, 1.0))
    return float(max(dx_raw, 1.0)), float(max(dy_raw, 1.0))


def _detect_spatial_dims(ds: Any) -> tuple[str, str]:
    dims = list(ds.dims)
    for y_cand, x_cand in [("y", "x"), ("lat", "lon"), ("latitude", "longitude"), ("row", "col")]:
        if y_cand in dims and x_cand in dims:
            return y_cand, x_cand
    non_time = [d for d in dims if d != "time"]
    if len(non_time) >= 2:
        return str(non_time[0]), str(non_time[1])
    raise ValueError(f"Could not infer 2D spatial dimensions from dataset dims {dims}")


def grid_model_from_xarray(
    ds: Any,
    preset: str | None = "vic",
    config: Any = None,
    dx_m: float | None = None,
    dy_m: float | None = None,
    mask_var: str | None = "mask",
    elevation_var: str | None = "elevation_m",
    slope_var: str | None = "slope",
    flow_dir_var: str | None = "flow_dir",
    land_cover_var: str | None = "land_cover",
    cell_to_reach_var: str | None = "cell_to_reach",
    **kwargs: Any,
) -> drip.Model:
    """Build a gridded ``drip.Model`` directly from a georeferenced ``xarray.Dataset``."""
    _require_xarray()
    y_dim, x_dim = _detect_spatial_dims(ds)
    ny, nx = int(ds.sizes[y_dim]), int(ds.sizes[x_dim])
    inferred_dx, inferred_dy = _infer_grid_spacing_m(ds, y_dim, x_dim)
    dx = float(dx_m) if dx_m is not None else inferred_dx
    dy = float(dy_m) if dy_m is not None else inferred_dy

    def _opt_2d(var_name: str | None, dtype: Any = np.float64) -> np.ndarray | None:
        if var_name and var_name in ds:
            da = ds[var_name]
            if set(da.dims) >= {y_dim, x_dim}:
                da = da.transpose(y_dim, x_dim)
            return np.asarray(da.values, dtype=dtype)
        return None

    return drip.create_grid_model(
        shape=(ny, nx),
        dx_m=dx,
        dy_m=dy,
        config=config,
        preset=preset,
        mask=_opt_2d(mask_var, dtype=bool),
        elevation_m=_opt_2d(elevation_var),
        slope=_opt_2d(slope_var),
        flow_dir=_opt_2d(flow_dir_var, dtype=np.int32),
        land_cover=_opt_2d(land_cover_var, dtype=object),
        cell_to_reach=_opt_2d(cell_to_reach_var, dtype=np.int32),
        **kwargs,
    )


def _extract_var_chunk(
    ds_chunk: Any,
    candidates: list[str],
    var_map: dict[str, str],
    target_dims: tuple[str, ...],
    convert_precip: bool = False,
    convert_temp: bool = False,
) -> np.ndarray | None:
    for name in candidates:
        v = var_map.get(name, name)
        if v in ds_chunk:
            da = ds_chunk[v]
            if all(d in da.dims for d in target_dims):
                da = da.transpose(*target_dims)
            arr = np.asarray(da.values, dtype=np.float64).copy()
            units = str(da.attrs.get("units", "")).strip().lower()
            if convert_precip and units in {"m", "meter", "meters", "m/day", "m/d", "m d-1"}:
                arr *= 1000.0
            if convert_temp and units in {"k", "kelvin", "degk"}:
                arr -= 273.15
            return arr
    return None


def run_xarray(
    model: drip.Model,
    ds: Any,
    var_map: dict[str, str] | None = None,
    time_chunk: int | None = None,
    return_grids: bool = True,
    num_threads: int | None = None,
    reach_inflows: Any = None,
    reach_diversions: Any = None,
    reservoir_releases: Any = None,
) -> Any:
    """Run ``model`` against an ``xarray.Dataset`` (NetCDF or cloud Zarr) and return a georeferenced ``xarray.Dataset``.

    When ``time_chunk`` is set (e.g. ``time_chunk=365``), streams the dataset in bounded time windows
    without resetting model state between chunks, allowing multi-decade continental Zarr runs on
    limited memory while producing bit-for-bit identical results to an unchunked run.
    """
    xr = _require_xarray()
    vmap = dict(var_map or {})
    if "time" not in ds.dims:
        raise ValueError("Forcing xarray.Dataset must include a 'time' dimension")

    n_steps = int(ds.sizes["time"])
    is_grid = getattr(model, "grid_shape", None) is not None
    if is_grid:
        y_dim, x_dim = _detect_spatial_dims(ds)
        target_dims: tuple[str, ...] = ("time", y_dim, x_dim)
    else:
        y_dim, x_dim = "y", "x"
        target_dims = ("time",)

    chunk_size = n_steps if (time_chunk is None or time_chunk <= 0) else int(time_chunk)

    n_reaches = len(model.streamflow)
    # Normalize optional water-management arrays once if provided so chunk slicing is exact
    norm_inflows = (
        drip.io.normalize_reach_series(reach_inflows, n_steps, n_reaches, "reach_inflows", 0.0)
        if reach_inflows is not None
        else None
    )
    norm_divs = (
        drip.io.normalize_reach_series(reach_diversions, n_steps, n_reaches, "reach_diversions", 0.0)
        if reach_diversions is not None
        else None
    )
    norm_rels = (
        drip.io.normalize_reach_series(
            reservoir_releases, n_steps, n_reaches, "reservoir_releases", float("nan")
        )
        if reservoir_releases is not None
        else None
    )

    chunks_out: list[Any] = []
    cum_err = 0.0
    ext_in = 0.0
    div_out = 0.0
    deep_leak = 0.0

    for start in range(0, n_steps, chunk_size):
        stop = min(start + chunk_size, n_steps)
        sub = ds.isel(time=slice(start, stop))

        p = _extract_var_chunk(
            sub, ["precip_mm", "pr", "precip", "precipitation", "tp"], vmap, target_dims, convert_precip=True
        )
        t = _extract_var_chunk(
            sub, ["temp_c", "t2m", "tmean", "temperature", "tas"], vmap, target_dims, convert_temp=True
        )
        if p is None or t is None:
            raise KeyError("Could not find precipitation and temperature variables in xarray.Dataset")

        tmin = _extract_var_chunk(sub, ["temp_min", "tmin", "tmmn", "temp_min_c"], vmap, target_dims, convert_temp=True)
        tmax = _extract_var_chunk(sub, ["temp_max", "tmax", "tmmx", "temp_max_c"], vmap, target_dims, convert_temp=True)
        srad = _extract_var_chunk(sub, ["solar_rad", "srad", "ssrd"], vmap, target_dims)
        vp = _extract_var_chunk(sub, ["vapor_press", "vapor_pressure_kpa"], vmap, target_dims)
        ws = _extract_var_chunk(sub, ["wind_speed", "vs", "wind_speed_m_s"], vmap, target_dims)
        pet = _extract_var_chunk(sub, ["pet", "pet_mm"], vmap, target_dims)

        ts_vals = sub.coords["time"].values if "time" in sub.coords else None

        res = model.run(
            p,
            t,
            solar_rad=srad,
            vapor_press=vp,
            wind_speed=ws,
            pet=pet,
            temp_min=tmin,
            temp_max=tmax,
            return_grids=return_grids if is_grid else None,
            num_threads=num_threads,
            timestamps=ts_vals,
            reach_inflows=norm_inflows[start:stop] if norm_inflows is not None else None,
            reach_diversions=norm_divs[start:stop] if norm_divs is not None else None,
            reservoir_releases=norm_rels[start:stop] if norm_rels is not None else None,
        )
        cum_err += float(res.cumulative_balance_error_m3)
        ext_in += float(res.external_inflow_m3)
        div_out += float(res.diversion_outflow_m3)
        deep_leak += float(res.deep_leakage_m3)
        chunks_out.append(res)

    # Assemble georeferenced xarray.Dataset
    coords: dict[str, Any] = {
        "time": ds.coords["time"].values if "time" in ds.coords else np.arange(n_steps),
        "reach": np.arange(n_reaches, dtype=np.int64),
    }
    if is_grid:
        if y_dim in ds.coords:
            coords[y_dim] = ds.coords[y_dim].values
        if x_dim in ds.coords:
            coords[x_dim] = ds.coords[x_dim].values

    data_vars: dict[str, Any] = {
        "streamflow_m3_s": (
            ("time",),
            np.concatenate([c.streamflow_m3_s for c in chunks_out], axis=0),
            {"units": "m3 s-1", "long_name": "Basin outlet streamflow"},
        ),
        "reach_streamflow_m3_s": (
            ("time", "reach"),
            np.concatenate([c.reach_streamflow_m3_s for c in chunks_out], axis=0),
            {"units": "m3 s-1", "long_name": "Streamflow per channel reach"},
        ),
        "mean_swe_mm": (
            ("time",),
            np.concatenate([c.mean_swe_mm for c in chunks_out], axis=0),
            {"units": "mm", "long_name": "Basin-mean snow water equivalent"},
        ),
        "mean_soil_moisture": (
            ("time",),
            np.concatenate([c.mean_soil_moisture for c in chunks_out], axis=0),
            {"units": "m3 m-3", "long_name": "Basin-mean volumetric soil moisture"},
        ),
    }

    if is_grid and return_grids:
        grid_meta = {
            "et_mm": ("mm", "Actual evapotranspiration"),
            "surface_runoff_mm": ("mm", "Surface runoff"),
            "overland_flow_mm": ("mm", "Routed overland flow"),
            "overland_storage_mm": ("mm", "Overland ponded storage"),
            "swe_mm": ("mm", "Snow water equivalent"),
            "soil_moisture": ("m3 m-3", "Volumetric soil moisture"),
            "recharge_mm": ("mm", "Deep groundwater recharge"),
        }
        for key, (units, long_name) in grid_meta.items():
            if key in chunks_out[0]:
                data_vars[key] = (
                    ("time", y_dim, x_dim),
                    np.concatenate([c[key] for c in chunks_out], axis=0),
                    {"units": units, "long_name": long_name},
                )

    attrs = {
        "engine": "drip-hydrology",
        "schema_version": drip.SCHEMA_VERSION,
        "cumulative_balance_error_m3": cum_err,
        "external_inflow_m3": ext_in,
        "diversion_outflow_m3": div_out,
        "deep_leakage_m3": deep_leak,
    }
    if "crs" in ds.attrs:
        attrs["crs"] = ds.attrs["crs"]
    return xr.Dataset(data_vars=data_vars, coords=coords, attrs=attrs)


def open_zarr_forcings(store: str | Path, **kwargs: Any) -> Any:
    """Open a local or cloud Zarr forcing store as a lazy ``xarray.Dataset``."""
    xr = _require_xarray()
    try:
        import zarr  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "zarr is required to open Zarr stores. Install with: uv pip install 'drip-hydrology[geo]'"
        ) from exc
    return xr.open_zarr(store, **kwargs)


def load_raster_grid(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Load a single-band GeoTIFF raster into `(ndarray, metadata)` using optional `rasterio`."""
    try:
        import rasterio
    except ImportError as exc:
        raise ImportError(
            "rasterio is required to read GeoTIFF rasters. Install with: uv pip install rasterio"
        ) from exc
    with rasterio.open(path) as src:
        arr = src.read(1)
        meta = {
            "crs": str(src.crs) if src.crs else None,
            "transform": tuple(src.transform),
            "nodata": src.nodata,
            "res": src.res,
            "shape": arr.shape,
        }
        return arr, meta


def load_vector_catchments(path: str | Path) -> list[dict[str, Any]]:
    """Load catchment attributes from GeoParquet, GeoPackage, or Shapefile via optional `geopandas`."""
    try:
        import geopandas as gpd
    except ImportError as exc:
        raise ImportError(
            "geopandas is required to read GeoParquet/GeoPackage vectors. Install with: uv pip install geopandas"
        ) from exc
    p = Path(path)
    gdf = gpd.read_parquet(p) if p.suffix.lower() in {".parquet", ".geoparquet"} else gpd.read_file(p)
    cols = [c for c in gdf.columns if c != gdf.geometry.name]
    return gdf[cols].to_dict(orient="records")

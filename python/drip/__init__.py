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

"""drip: Fast, modular, physically-based hydrology playground in Rust with Python bindings."""

from typing import Any
import numpy as np
from ._drip import (
    HAS_DIFF,
    SCHEMA_VERSION,
    Model,
    ModelConfig,
    available_threads,
    get_num_threads,
    schema,
    set_num_threads,
    valid_hru_params,
)
if HAS_DIFF:
    from ._drip import NeuralTrainer
else:
    class NeuralTrainer:  # type: ignore[no-redef]
        """Placeholder raised when drip-hydrology was compiled without the optional 'diff' feature."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "NeuralTrainer requires the optional 'diff' Rust feature (candle-core). "
                "Build from source with: maturin develop --release --features diff"
            )

from .results import SimulationResult
from . import metrics
from .metrics import calculate_signatures, diagnose
from . import calibration
from .calibration import calibrate
from . import io
from . import geo
from . import cluster
from . import ai
from .config import build_from_config, run_from_config, load_config

__version__ = "0.1.0"
__all__ = [
    "HAS_DIFF",
    "SCHEMA_VERSION",
    "Model",
    "ModelConfig",
    "NeuralTrainer",
    "SimulationResult",
    "schema",
    "valid_hru_params",
    "set_num_threads",
    "get_num_threads",
    "available_threads",
    "metrics",
    "calculate_signatures",
    "diagnose",
    "calibration",
    "calibrate",
    "io",
    "geo",
    "cluster",
    "create_distributed_model",
    "create_grid_model",
    "apply_land_cover",
    "design_storm",
    "presets",
    "land_cover_profiles",
    "build_from_config",
    "run_from_config",
    "load_config",
    "ai",
]


def land_cover_profiles() -> dict[str, dict]:
    """Default physical parameter profiles for canonical land cover classes."""
    return {
        "forest": {
            "canopy_max_storage_mm": 3.5,
            "vic_b_infilt": 0.25,
            "scs_curve_number": 60.0,
            "impervious_fraction": 0.0,
            "overland_manning_n": 0.35,
            "monthly_lai": [1.2, 1.2, 1.5, 2.5, 4.0, 4.8, 5.0, 4.8, 3.8, 2.5, 1.6, 1.2],
            "monthly_albedo": [0.12, 0.12, 0.13, 0.14, 0.15, 0.16, 0.16, 0.15, 0.15, 0.14, 0.13, 0.12],
        },
        "grassland": {
            "canopy_max_storage_mm": 1.2,
            "vic_b_infilt": 0.18,
            "scs_curve_number": 72.0,
            "impervious_fraction": 0.0,
            "overland_manning_n": 0.15,
            "monthly_lai": [0.5, 0.5, 0.8, 1.5, 2.2, 2.8, 2.6, 2.2, 1.8, 1.2, 0.7, 0.5],
            "monthly_albedo": [0.16, 0.16, 0.17, 0.18, 0.19, 0.20, 0.20, 0.19, 0.18, 0.17, 0.16, 0.16],
        },
        "cropland": {
            "canopy_max_storage_mm": 1.5,
            "vic_b_infilt": 0.18,
            "scs_curve_number": 78.0,
            "impervious_fraction": 0.0,
            "overland_manning_n": 0.08,
            "monthly_lai": [0.2, 0.2, 0.4, 1.0, 2.5, 4.2, 4.5, 4.0, 2.0, 0.8, 0.3, 0.2],
            "monthly_albedo": [0.18, 0.18, 0.17, 0.16, 0.18, 0.20, 0.20, 0.19, 0.18, 0.17, 0.18, 0.18],
        },
        "urban": {
            "canopy_max_storage_mm": 0.5,
            "vic_b_infilt": 0.05,
            "scs_curve_number": 90.0,
            "impervious_fraction": 0.50,
            "overland_manning_n": 0.015,
            "monthly_lai": [0.5] * 12,
            "monthly_albedo": [0.14] * 12,
        },
        "bare_soil": {
            "canopy_max_storage_mm": 0.0,
            "vic_b_infilt": 0.10,
            "scs_curve_number": 85.0,
            "impervious_fraction": 0.0,
            "overland_manning_n": 0.05,
            "monthly_lai": [0.0] * 12,
            "monthly_albedo": [0.25] * 12,
        },
        "wetland": {
            "canopy_max_storage_mm": 2.0,
            "vic_b_infilt": 0.35,
            "scs_curve_number": 98.0,
            "impervious_fraction": 0.0,
            "overland_manning_n": 0.25,
            "monthly_lai": [0.5, 0.5, 1.0, 2.0, 3.0, 3.8, 4.0, 3.8, 2.8, 1.8, 0.8, 0.5],
            "monthly_albedo": [0.10] * 12,
        },
    }


def presets() -> dict[str, dict]:
    """Return catalog of pre-configured hydrological model presets and calibration bounds."""
    return {
        "hec_hms": {
            "name": "USACE HEC-HMS",
            "description": "Event & flood modeling (SCS Curve Number + SCS/Clark Unit Hydrograph + Muskingum)",
            "default_dt_seconds": 3600.0,
            "calibration_bounds": {
                "scs_curve_number": (50.0, 95.0),
                "uh_lag_hours": (0.5, 10.0),
                "muskingum_k_hours": (0.5, 24.0),
                "muskingum_x": (0.05, 0.45),
            },
        },
        "vic": {
            "name": "UW VIC-3L",
            "description": "Macroscale Land Surface Hydrology (3-layer soil + VIC b-curve infiltration + ARNO baseflow)",
            "default_dt_seconds": 86400.0,
            "calibration_bounds": {
                "vic_b_infilt": (0.01, 0.50),
                "arno_d1": (0.1, 30.0),
                "arno_d2": (0.1, 0.95),
                "arno_d4": (1.0, 4.0),
                "canopy_max_storage_mm": (0.5, 8.0),
            },
        },
        "wrf_hydro": {
            "name": "NCAR WRF-Hydro / NOAA NWM",
            "description": "Coupled Land Surface Model (Noah-MP Schaake infiltration + 2D Darcy + NHD Muskingum-Cunge)",
            "default_dt_seconds": 3600.0,
            "calibration_bounds": {
                "noah_refkdt": (0.5, 8.0),
                "tc_hours": (0.5, 12.0),
                "manning_n": (0.02, 0.12),
                "baseflow_k": (0.001, 0.10),
            },
        },
        "swat": {
            "name": "USDA SWAT",
            "description": "Continuous Agricultural Basin Model (Moisture-retention CN + Travel-time percolation + surlag)",
            "default_dt_seconds": 86400.0,
            "calibration_bounds": {
                "scs_curve_number": (55.0, 90.0),
                "swat_surlag": (0.5, 12.0),
                "baseflow_k": (0.005, 0.15),
                "linear_interflow_k": (0.005, 0.10),
            },
        },
        "topmodel": {
            "name": "Beven & Kirkby TOPMODEL",
            "description": "Hillslope Topographic Index Model (Variable saturated contributing area + exponential baseflow)",
            "default_dt_seconds": 86400.0,
            "calibration_bounds": {
                "topmodel_m": (0.005, 0.10),
                "topmodel_ln_te": (0.5, 6.0),
                "topmodel_ti_mean": (5.0, 15.0),
            },
        },
        "hbv": {
            "name": "SMHI HBV-96",
            "description": "Conceptual Reservoir Catchment Model (Beta soil routine + power-law reservoir routing)",
            "default_dt_seconds": 86400.0,
            "calibration_bounds": {
                "hbv_beta": (1.0, 5.0),
                "snow_melt_factor_mm_c_d": (1.5, 6.0),
                "linear_interflow_k": (0.01, 0.20),
                "baseflow_k": (0.005, 0.08),
            },
        },
        "wflow_sbm": {
            "name": "Deltares Wflow.jl SBM",
            "description": "Distributed Land Hydrology SBM Model (Gash canopy + HBV snow/glaciers + Feddes ET + SBM multi-layer soil + kinematic wave)",
            "default_dt_seconds": 86400.0,
            "calibration_bounds": {
                "f_kv_decay_m": (0.1, 5.0),
                "canopy_max_storage_mm": (0.5, 6.0),
                "snow_melt_factor_mm_c_d": (1.5, 6.0),
                "capillary_max_depth_m": (0.5, 5.0),
            },
        },
        "wflow": {
            "name": "Deltares Wflow.jl SBM",
            "description": "Distributed Land Hydrology SBM Model (Gash canopy + HBV snow/glaciers + Feddes ET + SBM multi-layer soil + kinematic wave)",
            "default_dt_seconds": 86400.0,
            "calibration_bounds": {
                "f_kv_decay_m": (0.1, 5.0),
                "canopy_max_storage_mm": (0.5, 6.0),
                "snow_melt_factor_mm_c_d": (1.5, 6.0),
                "capillary_max_depth_m": (0.5, 5.0),
            },
        },
    }


def design_storm(
    total_depth_mm: float,
    duration_hours: float = 24.0,
    dt_seconds: float = 3600.0,
    storm_type: str = "scs_type_ii",
) -> np.ndarray:
    """Generate a synthetic design storm rainfall hyetograph in mm per timestep.
    
    Supported types:
      - 'scs_type_i', 'scs_type_ia', 'scs_type_ii', 'scs_type_iii'
      - 'alternating_block'
    """
    dt_hours = dt_seconds / 3600.0
    n_steps = max(1, int(round(duration_hours / dt_hours)))
    t_eval = np.linspace(0.0, duration_hours, n_steps + 1)

    storm_lower = storm_type.lower()
    if storm_lower.startswith("scs"):
        t_ref = np.array([
            0.0, 2.0, 4.0, 6.0, 8.0, 9.0, 9.5, 10.0, 10.5, 11.0, 11.5, 11.75,
            12.0, 12.25, 12.5, 13.0, 13.5, 14.0, 16.0, 18.0, 20.0, 24.0,
        ])
        if "type_ia" in storm_lower:
            f_ref = np.array([
                0.000, 0.050, 0.106, 0.178, 0.264, 0.320, 0.355, 0.395, 0.444,
                0.505, 0.590, 0.640, 0.690, 0.730, 0.765, 0.810, 0.845, 0.875,
                0.920, 0.950, 0.975, 1.000,
            ])
        elif "type_i" in storm_lower and "type_ia" not in storm_lower:
            f_ref = np.array([
                0.000, 0.035, 0.076, 0.125, 0.194, 0.245, 0.278, 0.315, 0.364,
                0.432, 0.540, 0.600, 0.663, 0.710, 0.748, 0.795, 0.830, 0.860,
                0.910, 0.945, 0.970, 1.000,
            ])
        elif "type_iii" in storm_lower:
            f_ref = np.array([
                0.000, 0.020, 0.043, 0.072, 0.110, 0.134, 0.148, 0.164, 0.184,
                0.210, 0.250, 0.320, 0.600, 0.700, 0.750, 0.800, 0.835, 0.870,
                0.920, 0.950, 0.972, 1.000,
            ])
        else:  # Type II default
            f_ref = np.array([
                0.000, 0.022, 0.048, 0.080, 0.120, 0.147, 0.163, 0.181, 0.204,
                0.235, 0.283, 0.387, 0.663, 0.735, 0.772, 0.820, 0.848, 0.880,
                0.925, 0.952, 0.972, 1.000,
            ])

        t_scaled = (t_eval / duration_hours) * 24.0
        cum_frac = np.interp(t_scaled, t_ref, f_ref)
        cum_depth = cum_frac * total_depth_mm
        hyetograph = np.diff(cum_depth)
    else:
        # Alternating block method
        t_arr = np.linspace(dt_hours, duration_hours, n_steps)
        cum_depth = total_depth_mm * (t_arr / duration_hours) ** 0.45
        increments = np.diff(np.insert(cum_depth, 0, 0.0))
        sorted_inc = np.sort(increments)[::-1]

        hyetograph = np.zeros(n_steps)
        mid = n_steps // 2
        hyetograph[mid] = sorted_inc[0]
        left = mid - 1
        right = mid + 1
        for k in range(1, len(sorted_inc)):
            if k % 2 == 1 and left >= 0:
                hyetograph[left] = sorted_inc[k]
                left -= 1
            elif right < n_steps:
                hyetograph[right] = sorted_inc[k]
                right += 1
            elif left >= 0:
                hyetograph[left] = sorted_inc[k]
                left -= 1

    return np.maximum(0.0, hyetograph)


VALID_HRU_PARAMS = set(valid_hru_params())


def create_distributed_model(
    config: ModelConfig | str | None = None,
    subbasins: list[dict] | None = None,
    reaches: list[dict] | None = None,
    lateral_connections: list[dict] | None = None,
    params: dict[str, float] | None = None,
    preset: str | None = None,
    custom_profiles: dict[str, dict] | None = None,
) -> Model:
    """Create a multi-subbasin distributed model connected by a river network DAG."""
    subbasins = subbasins or []
    reaches = reaches or []

    preset_name: str | None = preset
    if isinstance(config, str):
        preset_name = preset_name or config
        cfg = ModelConfig.from_preset(config)
    elif config is not None:
        cfg = config
    elif preset_name is not None:
        cfg = ModelConfig.from_preset(preset_name)
    else:
        preset_name = "vic"
        cfg = ModelConfig.from_preset("vic")

    # Map potentially non-contiguous or out-of-order reach_idx IDs onto dense 0..N-1 indices
    reach_id_to_pos: dict[int, int] = {}
    for pos, r in enumerate(reaches):
        rid = int(r["reach_idx"]) if r.get("reach_idx") is not None else pos
        reach_id_to_pos[rid] = pos

    def _map_reach_id(raw_id: Any) -> int:
        rid = int(raw_id)
        return reach_id_to_pos.get(rid, rid)

    subbasin_areas = []
    subbasin_to_reach = []
    infiltration_overrides: list[str | None] = []
    transform_overrides: list[str | None] = []
    generated_params = {}
    hru_monthly_lai = {}
    hru_monthly_albedo = {}

    profiles = land_cover_profiles()
    if custom_profiles:
        profiles.update(custom_profiles)
    current_hru_idx = 0

    for sb in subbasins:
        total_area_m2 = float(sb.get("area_m2", sb.get("area_km2", 1.0) * 1e6))
        reach_idx = _map_reach_id(sb["reach_idx"])
        sb_infil_ov = sb.get("infiltration") or sb.get("infiltration_override")
        sb_trans_ov = sb.get("transform") or sb.get("transform_override")

        tiles = sb.get("land_covers") or sb.get("tiles") or sb.get("hrus")
        bands = sb.get("elevation_bands") or sb.get("snow_bands")
        ref_elev = float(sb.get("elevation_m", 500.0))
        lapse_rate = float(sb.get("lapse_rate_c_km", 6.5))

        if tiles or bands:
            eff_tiles = tiles or [{"type": sb.get("land_cover", "grassland"), "fraction": 1.0}]
            eff_bands = bands or [{"elevation_m": ref_elev, "fraction": 1.0}]

            for tile in eff_tiles:
                t_frac = float(tile.get("fraction", 1.0 / len(eff_tiles)))
                t_type = str(tile.get("type", tile.get("land_cover", "grassland"))).lower()
                prof = profiles.get(t_type, profiles.get("grassland", {}))
                t_infil_ov = tile.get("infiltration") or tile.get("infiltration_override") or sb_infil_ov
                t_trans_ov = tile.get("transform") or tile.get("transform_override") or sb_trans_ov

                for band in eff_bands:
                    b_frac = float(band.get("fraction", 1.0 / len(eff_bands)))
                    hru_area = total_area_m2 * t_frac * b_frac
                    subbasin_areas.append(hru_area)
                    subbasin_to_reach.append(reach_idx)
                    infiltration_overrides.append(str(t_infil_ov) if t_infil_ov else None)
                    transform_overrides.append(str(t_trans_ov) if t_trans_ov else None)

                    # Subbasin-level parameter inheritance (only known valid HRU params)
                    for k, v in sb.items():
                        if k in VALID_HRU_PARAMS and isinstance(v, (int, float)):
                            generated_params[f"{k}_{current_hru_idx}"] = float(v)

                    # Land cover profile defaults
                    for p_name, p_val in prof.items():
                        if p_name == "monthly_lai":
                            hru_monthly_lai[current_hru_idx] = [float(x) for x in p_val]
                        elif p_name == "monthly_albedo":
                            hru_monthly_albedo[current_hru_idx] = [float(x) for x in p_val]
                        elif p_name in VALID_HRU_PARAMS:
                            generated_params[f"{p_name}_{current_hru_idx}"] = float(p_val)

                    # Custom tile overrides
                    for k, v in tile.items():
                        if k == "monthly_lai" and isinstance(v, (list, tuple)):
                            hru_monthly_lai[current_hru_idx] = [float(x) for x in v]
                        elif k == "monthly_albedo" and isinstance(v, (list, tuple)):
                            hru_monthly_albedo[current_hru_idx] = [float(x) for x in v]
                        elif k in VALID_HRU_PARAMS and isinstance(v, (int, float)):
                            generated_params[f"{k}_{current_hru_idx}"] = float(v)

                    # Elevation and physical air-temperature lapse offset across all stages
                    band_elev = float(band.get("elevation_m", ref_elev))
                    generated_params[f"elevation_m_{current_hru_idx}"] = band_elev
                    delta_z = band_elev - ref_elev
                    if abs(delta_z) > 1e-3:
                        generated_params[f"temp_offset_c_{current_hru_idx}"] = -lapse_rate * (delta_z / 1000.0)

                    current_hru_idx += 1
        else:
            subbasin_areas.append(total_area_m2)
            subbasin_to_reach.append(reach_idx)
            infiltration_overrides.append(str(sb_infil_ov) if sb_infil_ov else None)
            transform_overrides.append(str(sb_trans_ov) if sb_trans_ov else None)
            if "elevation_m" in sb:
                generated_params[f"elevation_m_{current_hru_idx}"] = float(sb["elevation_m"])
            for k, v in sb.items():
                if k in VALID_HRU_PARAMS and isinstance(v, (int, float)):
                    generated_params[f"{k}_{current_hru_idx}"] = float(v)
            current_hru_idx += 1

    downstreams = []
    lengths = []
    widths = []
    slopes = []
    routing_overrides = []
    diversion_targets = []
    diversion_thresholds = []
    diversion_fractions = []

    has_any_diversion = False

    for r in reaches:
        ds = r.get("downstream")
        if ds is not None and str(ds).strip().lower() not in ["", "-1", "none", "null"]:
            downstreams.append(_map_reach_id(ds))
        else:
            downstreams.append(None)
        lengths.append(float(r.get("length_m", r.get("length_km", 5.0) * 1000.0)))
        widths.append(float(r.get("width_m", 15.0)))
        slopes.append(float(r.get("slope", 0.001)))

        r_override = r.get("routing") or r.get("routing_override")
        routing_overrides.append(str(r_override) if r_override else None)

        div_target = r.get("diversion_target")
        if div_target is None:
            div_target = r.get("diversion_target_reach")
        if div_target is not None and str(div_target).strip().lower() not in ["", "-1", "none", "null"]:
            has_any_diversion = True
            diversion_targets.append(_map_reach_id(div_target))
        else:
            diversion_targets.append(None)

        div_thresh = float(r.get("diversion_threshold_m3_s", 0.0))
        div_frac = float(r.get("diversion_fraction", 0.0))
        if div_frac > 0.0:
            has_any_diversion = True
        diversion_thresholds.append(div_thresh)
        diversion_fractions.append(div_frac)

    lat_conns = []
    if lateral_connections:
        for c in lateral_connections:
            lat_conns.append((
                int(c["from"]),
                int(c["to"]),
                float(c.get("distance_m", 1000.0)),
                float(c.get("width_m", 500.0)),
                float(c.get("transmissivity_m2_s", 0.05)),
            ))

    model = Model.distributed(
        config=cfg,
        subbasin_areas_m2=subbasin_areas,
        subbasin_to_reach=subbasin_to_reach,
        downstream_reaches=downstreams,
        reach_lengths_m=lengths,
        reach_widths_m=widths,
        reach_slopes=slopes,
        lateral_connections=lat_conns if lat_conns else None,
        routing_overrides=routing_overrides if any(routing_overrides) else None,
        diversion_targets=diversion_targets if has_any_diversion else None,
        diversion_thresholds=diversion_thresholds if has_any_diversion else None,
        diversion_fractions=diversion_fractions if has_any_diversion else None,
        preset=preset_name,
        infiltration_overrides=infiltration_overrides if any(infiltration_overrides) else None,
        transform_overrides=transform_overrides if any(transform_overrides) else None,
    )

    if generated_params:
        for k, v in generated_params.items():
            model.set_param(k, float(v))

    for hru_i, lai_vals in hru_monthly_lai.items():
        model.set_monthly_lai(hru_i, lai_vals)

    for hru_i, alb_vals in hru_monthly_albedo.items():
        model.set_monthly_albedo(hru_i, alb_vals)

    if params:
        model.set_params(params)

    return model


def create_grid_model(
    shape: tuple[int, int],
    dx_m: float = 1000.0,
    dy_m: float = 1000.0,
    config: ModelConfig | str | None = None,
    preset: str | None = None,
    mask: np.ndarray | None = None,
    elevation_m: np.ndarray | float | None = None,
    slope: np.ndarray | float | None = None,
    flow_length_m: np.ndarray | float | None = None,
    flow_dir: np.ndarray | None = None,
    stream_mask: np.ndarray | None = None,
    land_cover: np.ndarray | None = None,
    land_cover_map: dict | None = None,
    lateral_gw: bool = False,
    param_grids: dict[str, np.ndarray | float] | None = None,
    custom_profiles: dict[str, dict] | None = None,
    cell_to_reach: np.ndarray | list[int] | None = None,
    downstream_reaches: list[int | None] | None = None,
    reach_lengths_m: list[float] | None = None,
    reach_widths_m: list[float] | None = None,
    reach_slopes: list[float] | None = None,
) -> Model:
    """Create a 2D raster grid hydrological model with native [T, y, x] inputs and outputs.

    Parameters
    ----------
    shape : tuple[int, int]
        (ny, nx) raster grid dimensions.
    dx_m : float
        Grid cell width in meters (default 1000.0).
    dy_m : float
        Grid cell height in meters (default 1000.0).
    config : ModelConfig or str, optional
        Physics configuration or preset name. Defaults to 'vic' with kinematic_wave overland flow.
    preset : str, optional
        Preset model name (e.g. 'vic', 'hec_hms', 'hbv').
    mask : np.ndarray, optional
        2D boolean array (ny, nx) where True indicates active watershed cells.
    elevation_m : np.ndarray or float, optional
        2D DEM elevation in meters. If slope is not provided, cell slopes are calculated
        from DEM gradients.
    slope : np.ndarray or float, optional
        2D ground surface slope (m/m) for kinematic wave overland routing.
    flow_length_m : np.ndarray or float, optional
        2D overland flow length in meters across cell (defaults to sqrt(dx_m * dy_m)).
    flow_dir : np.ndarray, optional
        2D D8 flow direction grid (1=E, 2=SE, 4=S, 8=SW, 16=W, 32=NW, 64=N, 128=NE).
        Enables cell-to-cell kinematic wave overland routing.
    stream_mask : np.ndarray, optional
        2D boolean array where True indicates cells containing stream reaches that
        intercept hillslope overland runoff.
    land_cover : np.ndarray, optional
        2D array of land-cover class names or integer codes.
    land_cover_map : dict, optional
        Mapping from integer land-cover code to profile name (e.g. {1: 'forest', 2: 'urban'}).
    lateral_gw : bool
        If True, automatically connects adjacent active cells via 2D Darcy lateral groundwater links.
    param_grids : dict, optional
        Dictionary mapping parameter names to 2D numpy arrays or scalars.
    custom_profiles : dict, optional
        Custom land-cover parameter profiles overriding or extending land_cover_profiles().
    """
    ny, nx = shape

    preset_name: str | None = preset
    if isinstance(config, str):
        preset_name = preset_name or config
        cfg = ModelConfig.from_preset(config)
    elif config is not None:
        cfg = config
    elif preset_name is not None:
        cfg = ModelConfig.from_preset(preset_name)
    else:
        preset_name = "vic"
        cfg = ModelConfig.from_preset("vic")

    # Default to kinematic_wave overland flow for grid models unless transform explicitly customized
    d = cfg.to_dict()
    if d.get("transform") == "passthrough":
        d["transform"] = "kinematic_wave"
    dt = float(d.pop("dt_seconds", 86400.0))
    cfg = ModelConfig(**d, dt_seconds=dt)

    if mask is not None:
        mask_arr = np.asarray(mask, dtype=bool)
        if mask_arr.shape != (ny, nx):
            raise ValueError(f"Mask shape {mask_arr.shape} does not match grid shape {shape}")
    else:
        mask_arr = np.ones((ny, nx), dtype=bool)

    active_flat_indices = np.where(mask_arr.ravel())[0]
    n_active = len(active_flat_indices)
    if n_active == 0:
        raise ValueError("Grid has no active cells")
    flat_to_active = {flat_idx: hru_i for hru_i, flat_idx in enumerate(active_flat_indices)}

    # DEM elevation
    if isinstance(elevation_m, (int, float)):
        elev_arr = np.full((ny, nx), float(elevation_m), dtype=np.float64)
    elif elevation_m is not None:
        elev_arr = np.asarray(elevation_m, dtype=np.float64)
        if elev_arr.shape != (ny, nx):
            raise ValueError(f"elevation_m shape {elev_arr.shape} does not match grid shape {shape}")
    else:
        elev_arr = None

    # Slope
    if isinstance(slope, (int, float)):
        slope_arr = np.full((ny, nx), float(slope), dtype=np.float64)
    elif slope is not None:
        slope_arr = np.asarray(slope, dtype=np.float64)
    elif elev_arr is not None:
        gy, gx = np.gradient(elev_arr, dy_m, dx_m)
        slope_arr = np.maximum(1e-4, np.sqrt(gx**2 + gy**2))
    else:
        slope_arr = None

    # Flow length
    if isinstance(flow_length_m, (int, float)):
        fl_arr = np.full((ny, nx), float(flow_length_m), dtype=np.float64)
    elif flow_length_m is not None:
        fl_arr = np.asarray(flow_length_m, dtype=np.float64)
    else:
        fl_arr = None

    # D8 overland flow routing
    D8_DELTAS = {1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1)}
    overland_downstream = None

    if flow_dir is not None:
        fd = np.asarray(flow_dir, dtype=np.int32)
        sm = np.asarray(stream_mask, dtype=bool) if stream_mask is not None else None
        overland_downstream = []

        for hru_i, cell_idx in enumerate(active_flat_indices):
            r = cell_idx // nx
            c = cell_idx % nx
            if sm is not None and sm[r, c]:
                overland_downstream.append(None)
            else:
                code = int(fd[r, c])
                if code in D8_DELTAS:
                    dr, dc = D8_DELTAS[code]
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < ny and 0 <= nc < nx and mask_arr[nr, nc]:
                        target_flat = nr * nx + nc
                        target_hru = flat_to_active[target_flat]
                        overland_downstream.append(target_hru)
                    else:
                        overland_downstream.append(None)
                else:
                    overland_downstream.append(None)

    # 2D Darcy lateral groundwater connections
    lat_conns = []
    if lateral_gw or cfg.to_dict().get("lateral_gw", "isolated") != "isolated":
        for r in range(ny):
            for c in range(nx):
                if mask_arr[r, c]:
                    i = flat_to_active[r * nx + c]
                    if c + 1 < nx and mask_arr[r, c + 1]:
                        j = flat_to_active[r * nx + (c + 1)]
                        lat_conns.append((i, j, float(dx_m), float(dy_m), 0.05))
                    if r + 1 < ny and mask_arr[r + 1, c]:
                        j = flat_to_active[(r + 1) * nx + c]
                        lat_conns.append((i, j, float(dy_m), float(dx_m), 0.05))

    # Map cell_to_reach if provided as 2D grid or 1D list
    c2r_list = None
    if cell_to_reach is not None:
        c2r_arr = np.asarray(cell_to_reach)
        if c2r_arr.ndim == 2:
            if c2r_arr.shape != (ny, nx):
                raise ValueError(f"cell_to_reach shape {c2r_arr.shape} does not match grid shape {shape}")
            flat_c2r = c2r_arr.ravel()
            c2r_list = [int(flat_c2r[idx]) for idx in active_flat_indices]
        else:
            c2r_list = [int(x) for x in c2r_arr]

    ds_list = None
    if downstream_reaches is not None:
        ds_list = [
            int(x) if x is not None and str(x).strip().lower() not in ["none", "-1", "null"] else None
            for x in downstream_reaches
        ]

    model = Model.grid(
        config=cfg,
        shape=(ny, nx),
        dx_m=dx_m,
        dy_m=dy_m,
        mask=mask_arr,
        elevation_m=elev_arr,
        slope=slope_arr,
        flow_length_m=fl_arr,
        overland_manning_n=None,
        overland_downstream=overland_downstream,
        cell_to_reach=c2r_list,
        downstream_reaches=ds_list,
        reach_lengths_m=reach_lengths_m,
        reach_widths_m=reach_widths_m,
        reach_slopes=reach_slopes,
        lateral_connections=lat_conns if lat_conns else None,
        preset=preset_name,
    )

    if land_cover is not None:
        apply_land_cover(model, land_cover, land_cover_map=land_cover_map, custom_profiles=custom_profiles)

    if param_grids:
        for p_name, p_val in param_grids.items():
            if isinstance(p_val, np.ndarray):
                model.set_param_grid(p_name, np.asarray(p_val, dtype=np.float64))
            else:
                model.set_param(p_name, float(p_val))

    return model


def apply_land_cover(
    model: Model,
    land_cover: np.ndarray,
    land_cover_map: dict | None = None,
    custom_profiles: dict[str, dict] | None = None,
) -> None:
    """Update model HRU parameters across active cells based on a land-cover raster.

    Parameters
    ----------
    model : Model
        A drip Model instance created with create_grid_model.
    land_cover : np.ndarray
        2D array (ny, nx) of land-cover class names (strings) or integer codes.
    land_cover_map : dict, optional
        Dictionary mapping integer codes in land_cover to profile names (e.g. {1: 'forest', 2: 'urban'}).
    custom_profiles : dict, optional
        Dictionary of custom parameter profiles overriding defaults.
    """
    lc = np.asarray(land_cover)
    profiles = land_cover_profiles()
    if custom_profiles:
        profiles.update(custom_profiles)

    ny, nx = model.grid_shape if model.grid_shape is not None else lc.shape
    if lc.shape != (ny, nx):
        raise ValueError(f"Land cover array shape {lc.shape} does not match model grid shape {(ny, nx)}")

    unique_vals = np.unique(lc)

    for val in unique_vals:
        if val is None or str(val).lower() in ["none", "nan", "null"]:
            continue
        lc_name = land_cover_map.get(val, str(val)).lower() if land_cover_map else str(val).lower()
        prof = profiles.get(lc_name, profiles.get("grassland", {}))
        if not prof:
            continue

        cell_mask = (lc == val)

        for p_name in ["canopy_max_storage_mm", "vic_b_infilt", "scs_curve_number", "impervious_fraction", "overland_manning_n"]:
            if p_name in prof:
                grid = np.full((ny, nx), np.nan, dtype=np.float64)
                grid[cell_mask] = float(prof[p_name])
                model.set_param_grid(p_name, grid)

    # Apply monthly LAI and albedo per active cell
    active_indices = model.active_indices
    if active_indices is not None:
        for hru_i, cell_idx in enumerate(active_indices):
            r = cell_idx // nx
            c = cell_idx % nx
            val = lc[r, c]
            if val is None or str(val).lower() in ["none", "nan", "null"]:
                continue
            lc_name = land_cover_map.get(val, str(val)).lower() if land_cover_map else str(val).lower()
            prof = profiles.get(lc_name, profiles.get("grassland", {}))
            if "monthly_lai" in prof:
                model.set_monthly_lai(hru_i, [float(x) for x in prof["monthly_lai"]])
            if "monthly_albedo" in prof:
                model.set_monthly_albedo(hru_i, [float(x) for x in prof["monthly_albedo"]])

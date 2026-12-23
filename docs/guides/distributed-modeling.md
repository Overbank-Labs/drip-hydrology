# Distributed Catchment Modeling

This guide covers constructing multi-subbasin, semi-distributed, and fully distributed watershed models with `drip.create_distributed_model`.

---

## 1. Multi-Subbasin Discretization

In `drip`, a distributed catchment is composed of subbasins discharging into designated channel reaches:

```python
import drip

subbasins = [
    {"name": "Subbasin_0", "area_km2": 45.0, "reach_idx": 0},
    {"name": "Subbasin_1", "area_km2": 60.0, "reach_idx": 1},
]

reaches = [
    {"reach_idx": 0, "downstream": 1, "length_km": 15.0, "slope": 0.003, "width_m": 12.0},
    {"reach_idx": 1, "downstream": None, "length_km": 20.0, "slope": 0.001, "width_m": 25.0},
]

model = drip.create_distributed_model(
    preset="vic",
    subbasins=subbasins,
    reaches=reaches,
)
```

---

## 2. Sub-Grid Land-Cover Tiles & Canonical Profiles

When a subbasin contains heterogeneous vegetation and soil types, you can supply `land_covers` (or `tiles`) with fractional areas. `drip` automatically splits the subbasin into individual HRU columns:

```python
subbasins = [
    {
        "name": "North_Fork",
        "area_km2": 100.0,
        "reach_idx": 0,
        "land_covers": [
            {"type": "forest", "fraction": 0.60},
            {"type": "grassland", "fraction": 0.30},
            {"type": "urban", "fraction": 0.10},
        ],
    }
]
```

`drip` provides built-in parameter defaults and monthly Leaf Area Index (LAI) / albedo cycles via `drip.land_cover_profiles()`:

| Class Key | Canopy Max Storage ($S_c$) | Infiltration Shape ($b$) | SCS Curve Number ($CN$) | Impervious Fraction | Mean Summer LAI |
|:---|:---:|:---:|:---:|:---:|:---:|
| **`forest`** | 3.5 mm | 0.25 | 60.0 | 0.00 | 5.0 |
| **`grassland`** | 1.2 mm | 0.18 | 72.0 | 0.00 | 2.8 |
| **`cropland`** | 1.5 mm | 0.18 | 78.0 | 0.00 | 4.5 |
| **`urban`** | 0.5 mm | 0.05 | 90.0 | 0.50 | 0.5 |
| **`bare_soil`** | 0.0 mm | 0.10 | 85.0 | 0.00 | 0.0 |
| **`wetland`** | 2.0 mm | 0.35 | 98.0 | 0.00 | 4.0 |

You can override defaults or register custom profiles using `custom_profiles`:

```python
custom = {
    "orchard": {
        "canopy_max_storage_mm": 4.0,
        "vic_b_infilt": 0.22,
        "scs_curve_number": 65.0,
        "monthly_lai": [1.0, 1.0, 1.5, 2.5, 3.8, 4.2, 4.2, 4.0, 3.2, 2.0, 1.2, 1.0],
        "monthly_albedo": [0.15] * 12,
    }
}
model = drip.create_distributed_model(
    preset="vic",
    subbasins=subbasins,
    reaches=reaches,
    custom_profiles=custom,
)
```

---

## 3. Elevation Snow Bands & Temperature Lapse Rates

In mountainous catchments, orographic precipitation and elevation temperature gradients significantly impact snow accumulation and melt timing.

You can subdivide subbasins into elevation bands:

```python
subbasins = [
    {
        "name": "Alpine_Basin",
        "area_km2": 80.0,
        "reach_idx": 0,
        "elevation_m": 1800.0,      # Reference weather station elevation
        "lapse_rate_c_km": 6.5,     # Environmental lapse rate (°C per km)
        "elevation_bands": [
            {"elevation_m": 1500.0, "fraction": 0.25},
            {"elevation_m": 2000.0, "fraction": 0.45},
            {"elevation_m": 2600.0, "fraction": 0.30},
        ],
    }
]
```

`drip` automatically calculates the elevation offset $\Delta z = z_{\text{band}} - z_{\text{ref}}$ and adjusts rain/snow separation thresholds accordingly:

$$T_{\text{thresh, band}} = T_{\text{thresh, base}} + \Gamma \cdot \left(\frac{z_{\text{band}} - z_{\text{ref}}}{1000}\right)$$

---

## 4. Indexed Parameter Configuration

Parameters can be assigned globally or targeted to individual HRUs and Reaches using the `_<idx>` naming convention:

```python
# Set global canopy capacity for all HRUs
model.set_param("canopy_max_storage_mm", 2.5)

# Target specific HRU column 3:
model.set_param("vic_b_infilt_3", 0.38)

# Target reach index 1 channel roughness:
model.set_param("manning_n_1", 0.045)
```

---

## 5. Lateral Groundwater Darcy Connections

To enable 2D lateral Darcy groundwater transfer across subbasin centroids, supply `lateral_connections`:

```python
lateral_connections = [
    {
        "from": 0,                   # Aquifer cell index 0
        "to": 1,                     # Aquifer cell index 1
        "distance_m": 1500.0,        # Centroid distance
        "width_m": 800.0,            # Boundary width
        "transmissivity_m2_s": 0.04, # Hydraulic transmissivity
    }
]

model = drip.create_distributed_model(
    config=drip.ModelConfig(lateral_gw="darcy_network"),
    subbasins=subbasins,
    reaches=reaches,
    lateral_connections=lateral_connections,
)
```

---

## 6. 2D Raster Grid Modeling & Land-Cover Change

For land surface modeling (LSM) and evaluating land cover transitions, `drip.create_grid_model` provides a native 2D raster grid representation where inputs and outputs are structured as `[T, y, x]`.

### Creating a Grid Model

```python
import numpy as np
import drip

ny, nx = 50, 50

# Create a 50x50 grid (1 km resolution) with kinematic wave overland routing
model = drip.create_grid_model(
    shape=(ny, nx),
    dx_m=1000.0,
    dy_m=1000.0,
    preset="vic",
    elevation_m=dem_2d,      # 2D DEM; slopes auto-computed from gradient
    flow_dir=flow_dir_d8,    # Optional D8 directions for cell-to-cell overland cascade
    land_cover=lc_grid_2d,   # 2D array of class strings or integer codes
    lateral_gw=True,         # Auto-connects adjacent active cells with 2D Darcy links
)
```

### Native `[T, y, x]` Simulation

You can feed 3D gridded weather arrays (`[T, y, x]`) directly into `model.run()`:

```python
results = model.run(precip_mm=precip_3d, temp_c=temp_3d)

# Outputs are automatically returned as [T, y, x] rasters
et_grid = results["et_mm"]                    # Shape: [T, ny, nx]
runoff_grid = results["surface_runoff_mm"]    # Shape: [T, ny, nx]
overland_q = results["overland_flow_mm"]      # Shape: [T, ny, nx]
ponded_depth = results["overland_storage_mm"] # Shape: [T, ny, nx]
soil_moist = results["soil_moisture"]         # Shape: [T, ny, nx]
outlet_flow = results["streamflow_m3_s"]      # Shape: [T]
```

### Dynamic Land-Cover Change Scenarios

Update vegetation and surface parameters across the raster in-place without rebuilding:

```python
# Transition forest to urban across a development corridor
new_lc = np.copy(lc_grid_2d)
new_lc[20:30, 20:30] = "urban"

drip.apply_land_cover(model, new_lc)
model.reset()

scenario_results = model.run(precip_mm=precip_3d, temp_c=temp_3d)
```

---

## 5. Operational Water Management & Sub-Daily Timestamps

Pass `timestamps` (`datetime64`, ISO strings, or Unix epoch seconds) alongside optional reach water-management controls (`reach_inflows`, `reach_diversions`, `reservoir_releases`):

```python
import numpy as np
import drip

ts = np.arange("2024-06-01T00:00", "2024-06-03T00:00", dtype="datetime64[h]")
res = model.run(
    precip_mm=p_hourly,
    temp_c=t_hourly,
    timestamps=ts,
    reach_inflows={0: transbasin_import_m3_s},
    reach_diversions={1: canal_schedule_m3_s},
    reservoir_releases={2: prescribed_release_or_nan},
)

# Dict-compatible SimulationResult supports both attribute and key access
print(res.streamflow_m3_s, res["cumulative_balance_error_m3"])
```

---

## 6. Cloud Geospatial (`drip.geo`) & Sub-Basin Cluster Execution (`drip.cluster`)

For georeferenced `xarray.Dataset` / Zarr streaming (under the `[geo]` extra):

```python
model = drip.geo.grid_model_from_xarray(domain_ds, preset="vic")
out_ds = drip.geo.run_xarray(model, forcing_ds, time_chunk=365)
```

For multi-node continental river networks without MPI, partition reaches by sub-basin ID (e.g., HUC-6) and run topological waves across local processes, Dask, or Ray:

```python
net = drip.cluster.partition_distributed_basin(
    config=drip.ModelConfig.from_preset("vic"),
    subbasins=subbasins,
    reaches=reaches,
    partition_by="huc6",
    preset="vic",
)
res = net.run(precip_mm, temp_c, backend="processes", max_workers=4, threads_per_worker=1)
```

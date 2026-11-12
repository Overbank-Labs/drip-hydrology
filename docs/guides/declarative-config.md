# Declarative TOML / JSON & Web Data

`drip` includes a declarative configuration engine (`drip.config`) and CLI runner (`drip-run`) that allows researchers and engineers to build, calibrate, and execute distributed or lumped models directly from a single TOML or JSON file.

---

## TOML Schema Specification

```toml
# 1. Base Model Preset & Optional AI Natural Language Cue
preset = "vic" # "hec_hms" | "vic" | "wrf_hydro" | "swat" | "topmodel" | "hbv"
# ai_description = "High alpine basin in Colorado with granite bedrock and snowmelt peaks"

# 2. Physics Stage Overrides (Optional)
[physics]
groundwater = "karst_dual_porosity"
stream_aquifer = "riverbed_conductance"
routing = "muskingum_cunge"
dt_seconds = 86400.0

# 3. Domain & Topology Definition
[domain]
# Source option A: External GeoJSON or CSV files
subbasins_file = "subbasins.geojson" # or "subbasins.csv"
reaches_file = "flowlines.geojson"   # or "reaches.csv"

# Source option B: Live EPA NHDPlus REST extraction by HUC-8/12 code
# source = "nhdplus"
# huc = "06030002"

# Source option C: 2D Raster Grid
# type = "grid"
# shape = [50, 50]
# dx_m = 1000.0
# dy_m = 1000.0
# elevation_file = "dem.npy"
# flow_dir_file = "flow_dir.npy"
# land_cover_file = "land_cover.npy"
# lateral_gw = true

# 4. Model Parameters (Global or Subbasin-indexed)
[params]
canopy_max_storage_mm = 11.9
vic_b_infilt = 0.265
arno_d1 = 0.63
arno_d2 = 0.94
baseflow_k = 0.08
# params_file = "calibrated_parameters.json"

# 5. Weather Forcings
[forcings]
# Option A: Open-Meteo Archive API (Daily archive 1940-present)
source = "openmeteo"
lat = 34.624
lon = -86.306
start_date = "2023-01-01"
end_date = "2023-06-30"
timezone = "America/Chicago"

# Option B: Local CSV File
# source = "csv"
# path = "data/forcings.csv"
# columns = { precip_mm = "PRCP", temp_c = "TAVG", date = "DATE" }

# Option C: NetCDF Grid / ERA5
# source = "netcdf"
# path = "data/era5_forcings.nc"
# variables = { precip_mm = "tp", temp_c = "t2m" }

# Option D: Synthetic Design Storm
# source = "design_storm"
# total_depth_mm = 85.0
# duration_hours = 24.0
# storm_type = "scs_type_ii"

# 6. Streamflow Observations (For Validation & Calibration)
[observations]
# Option A: Live USGS NWIS Streamflow REST service
source = "usgs"
site_id = "03574500" # USGS Gauge ID
reach_idx = 9        # Connects observation to reach index 9
start_date = "2023-01-01"
end_date = "2023-06-30"

# Option B: Local CSV
# source = "csv"
# path = "data/gauged_flow.csv"
# flow_column = "flow_m3_s"

# 7. Automated Calibration (Optional)
[calibration]
enabled = false
max_evals = 150
metric = "kge" # "kge" | "nse" | "pearson_r"
# bounds = { vic_b_infilt = [0.01, 0.6], arno_d1 = [0.1, 30.0] }

# 8. Output Configuration
[output]
reach_idx = 9
streamflow_csv = "outputs/streamflow.csv"
params_json = "outputs/calibrated_params.json"
diagnostics_json = "outputs/diagnostics.json"
```

---

## Web Data Connectors

`drip.config` includes built-in HTTP connectors requiring zero API keys:

### 1. USGS NWIS Streamflow Connector
Fetches daily mean streamflow records and automatically converts discharge from cubic feet per second ($\text{cfs}$) to metric cubic meters per second ($\text{m}^3/\text{s}$):

```python
from drip.config import fetch_usgs_flow

flow_by_date = fetch_usgs_flow(
    site_id="03574500", # Paint Rock River near Woodville, AL
    start_date="2023-01-01",
    end_date="2023-06-30",
)
print("Jan 1 Flow:", flow_by_date["2023-01-01"], "m³/s")
```

### 2. Open-Meteo Weather Archive
Queries historical weather forcings (precipitation, mean/min/max 2-meter air temperature, and downward shortwave radiation) at any latitude/longitude:

```python
from drip.config import fetch_openmeteo_weather

weather = fetch_openmeteo_weather(
    lat=34.624,
    lon=-86.306,
    start_date="2023-01-01",
    end_date="2023-06-30",
    timezone="America/Chicago",
)
print("Total rainfall (mm):", sum(weather["precipitation_sum"]))
```

### 3. EPA NHDPlus Catchments & Flowlines
Queries the EPA NHDPlus MapServer REST endpoint for any HUC-8 or HUC-12 watershed boundary. Returns parsed subbasins and reach connectivity:

```python
from drip.config import fetch_nhdplus_hydrography

subbasins, reaches = fetch_nhdplus_hydrography(huc="06030002")
print(f"Loaded {len(subbasins)} catchments and {len(reaches)} flowlines.")
```

---

## Running from Python

You can build and execute a configured workflow with two functions:

```python
import drip

# 1. Build Model instance from config without executing
model = drip.build_from_config("examples/paint_rock.toml")

# 2. Or execute the entire pipeline (loading forcings, optional calibration, and outputs)
pipeline_output = drip.run_from_config("examples/paint_rock.toml")

results = pipeline_output["results"]
print("Outlet Streamflow:", results["streamflow_m3_s"])
if pipeline_output["diagnostics"]:
    print("KGE Score:", pipeline_output["diagnostics"]["metrics"]["kge"])
```

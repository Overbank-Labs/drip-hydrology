# drip 💧

Modular, physically-based hydrology engine in Rust with Python bindings.

`drip` provides a modular framework for mixing and matching hydrological process formulations (snowpack energy balance, canopy interception, infiltration, vadose percolation, groundwater aquifers, and river network routing) across any watershed topology. Built in Rust for thread safety and strict mass conservation ($\Delta S = P - \text{ET} - Q_{\text{out}} \pm \epsilon$), it exposes zero-copy NumPy bindings for notebooks and calibration loops.

---

## Features

- **Physics Playground**: Selectable formulations across all hydrological stages:
  - **Rain/Snow Split**: `Threshold`, `LinearRamp`, `WetBulb`
  - **Canopy**: `Bucket`, `Rutter`
  - **Snowpack**: `TempIndex`, `TempIndexRad`, `EnergyBalance2Layer`
  - **Evapotranspiration**: `PenmanMonteith`, `PriestleyTaylor`, `Hargreaves`, `Passthrough`
  - **Infiltration**: `VicVariableInfiltration`, `GreenAmpt`, `CurveNumber`, `Richards1DFiniteVol`
  - **Vadose Percolation**: `BrooksCorey`, `VanGenuchten`, `LinearBucket`
  - **Baseflow (Interflow)**: `Arno`, `Topmodel`, `LinearReservoir`, `PowerLaw`
  - **Groundwater & Aquifers**: `Passive`, `LinearReservoir`, `NonlinearPowerLaw`, `UnconfinedWaterTable`, `KarstDualPorosity`
  - **Lateral Subsurface**: `Isolated`, `DarcyNetwork` (2D finite-volume Darcy across connected aquifer units)
  - **Stream–Aquifer Exchange**: `OneWayGaining`, `RiverbedConductance` (gaining & losing river reaches)
  - **River Network Routing**: `MuskingumCunge`, `ImpulseResponse` (Unit Hydrograph), `KinematicWave`, `LumpedLag` through a topological DAG.
- **Strict Conservation**: Automated mass balance audit tracks every drop of water ($\Delta S = P - ET - Q_{out} \pm \epsilon$).
- **Multi-Core & Cluster Ready**: Intra-model Rayon parallelism across HRU columns, D8 overland waves, aquifers, Darcy networks, and reach DAG level sets; native `model.run_batch()` multi-core ensembles; GIL-released `run()`/`step()`; dynamic `num_threads` / `DRIP_NUM_THREADS` thread budgets; and full `pickle` support for Dask, Ray, PySpark, and `multiprocessing`.
- **Operational Water Management & Sub-Daily Diurnal Physics**: Native `timestamps` (`datetime64` / ISO / epoch) driving exact day-of-year and sub-daily diurnal ET/melt; reach boundary inflows, scheduled diversions, and rule-curve reservoirs (seasonal guide curves, environmental min flows, prescribed releases, and lake surface precip/evap).
- **Cloud Geospatial I/O & Zero-MPI Cluster Scaling**: Lean NumPy-only core plus optional `drip.geo` (`xarray.Dataset` & chunked Zarr streaming) and `drip.cluster` (hydrological sub-basin DAG partitioning across Dask, Ray, or `multiprocessing` `spawn` workers).
- **AI-Powered Setup & Diagnostics**: `drip.metrics` (`calculate_signatures`, `diagnose`), `drip.calibration` (multi-gauge & spatial zone/multiplier DDS), `drip.ai` (LLM physics design), and native stdio MCP server (`drip-mcp`).

---

## Python Quickstart

### 1. Installation (`uv`)

```bash
# Install with uv (standard package manager)
uv add drip-hydrology

# Optional geospatial / cluster extras
uv add "drip-hydrology[geo,cluster]"

# Or build from source (lean default wheel; add --features diff for Candle neural trainer)
uv pip install maturin
uv run maturin develop --release
```

### 2. Run a Simulation in Python

```python
import numpy as np
import drip

# Configure physics modules
config = drip.ModelConfig(
    snow="energy_balance_2layer",
    infiltration="vic_variable_infiltration",
    groundwater="unconfined_water_table",
    stream_aquifer="riverbed_conductance",
    routing="muskingum_cunge",
    dt_seconds=86400.0,
)

model = drip.Model(config)

# Synthetic weather forcing
precip_mm = np.array([0.0, 15.0, 35.0, 10.0, 2.0, 0.0])
temp_c = np.array([12.0, 8.0, 6.0, 9.0, 14.0, 16.0])

# Run simulation (compiled Rust core releases Python GIL)
results = model.run(precip_mm, temp_c)

print("Streamflow (m³/s):", results["streamflow_m3_s"])
print("Mean SWE (mm):", results["mean_swe_mm"])
print("Water balance error (m³):", results["cumulative_balance_error_m3"])
```

### 3. AI-Assisted Basin Design & Diagnostics

```python
from drip.ai import design_model, diagnose

# Automatically select physics formulations based on catchment features
config, rationale = design_model(
    "Semi-arid headwater basin in Arizona with monsoon flash floods, "
    "shallow gravel soils, and losing alluvial stream reaches."
)

print(rationale)
# -> Configures infiltration="green_ampt", stream_aquifer="riverbed_conductance", etc.

# Diagnose simulated hydrographs against gauge observations
eval_results = diagnose(simulated=results["streamflow_m3_s"], observed=obs_q)
print("KGE:", eval_results["metrics"]["kge"])
print("Diagnostic notes:", eval_results["diagnostic_notes"])
```

---

## Config-Driven Modeling & CLI

Modelers can run and calibrate distributed or lumped models directly from declarative TOML or JSON configs without writing Python scripts:

```bash
# Run simulation or calibration from a config file
drip-run examples/paint_rock.toml
```

### Python Config API

```python
import drip

# 1. Build a Model directly from a config file or dict
model = drip.build_from_config("examples/paint_rock.toml")

# 2. Or execute an end-to-end run/calibration workflow
output = drip.run_from_config("examples/paint_rock.toml")
results = output["results"]
print("Outlet Streamflow:", results["streamflow_m3_s"])
```

### Sample TOML Config

```toml
preset = "vic"

[physics]
groundwater = "karst_dual_porosity"
stream_aquifer = "riverbed_conductance"
routing = "muskingum_cunge"

[domain]
subbasins_file = "subbasins.geojson" # or .csv, or source = "nhdplus"
reaches_file = "flowlines.geojson"

[params]
vic_b_infilt = 0.265
canopy_max_storage_mm = 11.9

[forcings]
source = "openmeteo" # "csv" | "netcdf" | "openmeteo" | "design_storm"
lat = 34.624
lon = -86.306
start_date = "2023-01-01"
end_date = "2023-06-30"

[observations]
source = "usgs" # "usgs" | "csv"
site_id = "03574500"
reach_idx = 9
start_date = "2023-01-01"
end_date = "2023-06-30"

[output]
streamflow_csv = "output.csv"
```

---

## Command-Line Usage

The `drip` / `drip-run` command-line utility provides operational execution and schema discovery:

```bash
# Print complete model catalog and parameter metadata as JSON
drip --schema

# Run basin simulation, calibration, or distributed modeling from configuration
drip examples/paint_rock.toml
```

---

## Documentation

Full documentation with interactive diagrams, mathematical reference, case studies, and Python API reference is built with Material for MkDocs:

```bash
# Install doc dependencies
pip install ".[docs]"

# Serve live documentation locally
mkdocs serve

# Or build static HTML
mkdocs build
```

---

## Rust Core Testing

```bash
# Run unit and integration tests (including multi-reach 30-day basin simulations)
cargo test
```

---

## License

MIT

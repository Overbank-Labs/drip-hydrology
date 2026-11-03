# drip 💧

> Fast, modular, physically-based hydrology playground in Rust with first-class Python bindings and AI assistance.

`drip` lets you mix and match hydrological process formulations (snowpack, canopy, infiltration, vadose percolation, groundwater aquifers, and river network routing) per basin or hydrologic response unit (HRU). It is built for speed in Rust, verifies domain mass conservation to machine precision, and exposes zero-copy NumPy bindings for notebooks and calibration workflows.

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
- **Python & Zero-Copy NumPy**: Re-entrant simulation methods releasing Python's GIL for fast multi-threaded calibration loops.
- **AI-Powered Setup & Diagnostics**: `drip.ai` selects physics from basin descriptions, sets parameter priors, and diagnoses hydrograph errors (KGE, NSE, PBIAS, variability).
- **Model Context Protocol (MCP)**: Native stdio MCP server for agentic interaction (`drip-mcp`).

---

## Python Quickstart

### 1. Installation

```bash
# In your Python environment (Python 3.10+)
pip install maturin
maturin develop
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

# Run simulation (Rust executes multi-threaded and releases Python GIL)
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

## CLI Usage

The `drip` command-line utility provides operational execution and schema discovery:

```bash
# Print complete model catalog and parameter metadata as JSON
cargo run -p drip-cli -- schema

# Generate default configuration TOML
cargo run -p drip-cli -- init-config drip_config.toml

# Run basin simulation from CSV forcings
cargo run -p drip-cli -- run --config drip_config.toml --forcings forcings.csv --output streamflow.csv --threads 8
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

# Getting Started

Build instructions, basic lumped runs, and multi-subbasin distributed configurations.

---

## Installation

### Prerequisites

- **Python 3.10+** managed with [**`uv`**](https://docs.astral.sh/uv/) (standard package manager for `drip`).
- **Rust toolchain** (1.75+, only needed when building from source): Install via [rustup.rs](https://rustup.rs).

### 1. Install with `uv`

```bash
# Add drip-hydrology to a uv project
uv add drip-hydrology

# Include optional geospatial (xarray/Zarr) and cluster (Dask) extras
uv add "drip-hydrology[geo,cluster]"
```

Or build from source in release mode (lean default build, or add `--features diff` to enable the optional Candle neural trainer):

```bash
git clone https://github.com/Overbank-Labs/drip-hydrology.git
cd drip-hydrology

uv venv
uv pip install maturin ".[geo,cluster,ai,test,docs]"
uv run --no-sync maturin develop --release
```

### 2. Smoke Test

```python
import drip

print("drip version:", drip.__version__)
print("Presets available:", list(drip.presets().keys()))
```

---

## 1. Single-Catchment Run

To run a lumped catchment, start with a preset such as HBV:

```python
import numpy as np
import drip

# Initialize model using the SMHI HBV preset (daily timestep)
model = drip.Model.from_preset("hbv")

# Generate synthetic weather series
n_days = 30
np.random.seed(42)
precip_mm = np.random.exponential(scale=5.0, size=n_days)
temp_c = np.linspace(2.0, 18.0, n_days)

# Run simulation
output = model.run(precip_mm, temp_c)

# Output dictionary contains 1D NumPy arrays
print("Outlet Flow (m³/s):", output["streamflow_m3_s"][:5])
print("Mean SWE (mm):", output["mean_swe_mm"][:5])
print("Soil Moisture (fraction):", output["mean_soil_moisture"][:5])
print("Cumulative Mass Balance Error (m³):", output["cumulative_balance_error_m3"])
```

---

## 2. Multi-Subbasin Distributed Catchment

To model multiple subbasins with land-cover tiling and channel routing, use `drip.create_distributed_model`:

```python
import numpy as np
import drip

# Subbasin definitions with land-cover fractions
subbasins = [
    {
        "name": "Headwater_North",
        "area_km2": 45.0,
        "reach_idx": 0,
        "elevation_m": 750.0,
        "land_covers": [
            {"type": "forest", "fraction": 0.70},
            {"type": "grassland", "fraction": 0.30},
        ],
    },
    {
        "name": "Headwater_South",
        "area_km2": 60.0,
        "reach_idx": 1,
        "elevation_m": 620.0,
        "land_covers": [
            {"type": "cropland", "fraction": 0.85},
            {"type": "urban", "fraction": 0.15},
        ],
    },
    {
        "name": "Valley_Outlet",
        "area_km2": 35.0,
        "reach_idx": 2,
        "elevation_m": 380.0,
        "land_covers": [
            {"type": "wetland", "fraction": 0.40},
            {"type": "grassland", "fraction": 0.60},
        ],
    },
]

# River reach routing network (DAG)
# Reach 0 -> Reach 2
# Reach 1 -> Reach 2
# Reach 2 -> Outlet (None)
reaches = [
    {"reach_idx": 0, "downstream": 2, "length_km": 12.0, "slope": 0.004, "width_m": 8.0},
    {"reach_idx": 1, "downstream": 2, "length_km": 15.0, "slope": 0.003, "width_m": 10.0},
    {"reach_idx": 2, "downstream": None, "length_km": 20.0, "slope": 0.001, "width_m": 22.0},
]

# Instantiate distributed model using the VIC preset
model = drip.create_distributed_model(
    preset="vic",
    subbasins=subbasins,
    reaches=reaches,
)

# Run simulation
p = np.full(40, 10.0)
t = np.full(40, 15.0)
results = model.run(p, t)

# reach_streamflow_m3_s has shape [timesteps, num_reaches]
all_reaches_q = results["reach_streamflow_m3_s"]
outlet_q = results["streamflow_m3_s"]

print("Reach 0 Peak Q:", np.max(all_reaches_q[:, 0]), "m³/s")
print("Reach 1 Peak Q:", np.max(all_reaches_q[:, 1]), "m³/s")
print("Basin Outlet Peak Q:", np.max(outlet_q), "m³/s")
```

---

## 3. Running from Config Files

Run complete workflows from declarative TOML or JSON configs without writing Python scripts:

```bash
# Execute simulation and write outputs specified in config
drip-run examples/paint_rock.toml
```

Or inspect the schema from the command line:

```bash
# Dump the complete JSON parameter and physics schema
drip --schema
```

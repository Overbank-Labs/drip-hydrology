# drip

Modular, physically-based hydrology engine written in Rust with Python bindings.

Hydrological modeling often forces a trade-off: fast conceptual models with coarse approximations, or distributed physics models that are slow and difficult to configure. `drip` provides a modular playground where you can configure twelve physical processes across a watershed—with per-HRU overrides for infiltration and overland transform, and per-reach overrides for channel/reservoir routing.

The numerical core is written in Rust to guarantee thread safety and strict mass conservation ($\Delta S = P - \text{ET} - Q_{\text{out}} \pm \epsilon$). Simulation routines release Python's GIL, allowing calibration loops and ensemble simulations to scale across available CPU cores.

---

```mermaid
flowchart TD
    Atmosphere["Atmospheric Forcing<br/>(P, T, Solar, Wind, RH)"]
    RainSnow{"Rain / Snow Split<br/>Threshold | Linear Ramp | Wet Bulb"}
    Canopy["Canopy Interception<br/>Bucket | Rutter"]
    Snowpack["Snowpack Accumulation & Melt<br/>Temp-Index | Temp-Index + Rad | 2-Layer Energy Balance"]
    ET["Evapotranspiration<br/>Penman-Monteith | Priestley-Taylor | Hargreaves"]
    Infiltration{"Infiltration & Surface Runoff<br/>VIC b-Curve | Green-Ampt | Curve Number | Richards 1D | Schaake"}
    Transform["Overland Runoff Transform<br/>SCS UH | Clark UH | SWAT Surlag | Passthrough"]
    Percolation["Vadose Zone Percolation<br/>Brooks-Corey | Van Genuchten | Linear Bucket"]
    Interflow["Interflow / Baseflow<br/>ARNO | TOPMODEL | Linear Reservoir | Power Law"]
    Aquifer["Groundwater Aquifer<br/>Unconfined Table | Karst Dual-Porosity | Non-linear Power Law"]
    Darcy["2D Lateral Darcy Subsurface<br/>DarcyNetwork | Isolated"]
    StreamAquifer{"Stream-Aquifer Exchange<br/>One-Way Gaining | Riverbed Conductance"}
    Routing["River Network Routing (DAG)<br/>Muskingum-Cunge | Kinematic Wave | Muskingum | Level-Pool Reservoir"]
    Outlet["Basin Discharge Q(t)<br/>& Mass Balance Audit"]

    Atmosphere --> RainSnow
    RainSnow -->|Rainfall| Canopy
    RainSnow -->|Snowfall| Snowpack
    Canopy -->|Throughfall| Snowpack
    Snowpack -->|Liquid Water| Infiltration
    Canopy --> ET
    Infiltration -->|Surface Runoff| Transform
    Infiltration -->|Infiltrated| Percolation
    Percolation --> ET
    Percolation --> Interflow
    Percolation -->|Deep Recharge| Aquifer
    Aquifer <--> Darcy
    Aquifer <-->|Bidirectional| StreamAquifer
    Transform --> Routing
    Interflow --> Routing
    StreamAquifer --> Routing
    Routing --> Outlet
```

---

## Design Principles

- **Process Modularity**: Twelve interchangeable process stages. Test competing hypotheses (e.g., Green-Ampt vs. VIC variable infiltration) without changing model structure or file formats.
- **Classic Model Replication**: Pre-configured parameter profiles and stage selections matching operational models:
    - **USACE HEC-HMS**: Event and continuous flood routing (Curve Number, Unit Hydrograph, Muskingum).
    - **UW VIC-3L**: 3-layer macroscale soil column with statistical sub-grid infiltration and ARNO baseflow.
    - **NCAR WRF-Hydro / NOAA NWM**: Schaake infiltration, 2D lateral Darcy flow, and Muskingum-Cunge routing.
    - **USDA SWAT**: Moisture-dependent Curve Number, travel-time percolation, and surface runoff lag.
    - **TOPMODEL**: Topographic index distributions and exponential subsurface baseflow.
    - **SMHI HBV-96**: Beta soil routine and reservoir routing.
- **Topological Routing (DAG)**: River networks are represented as Directed Acyclic Graphs sorted into topological level sets via Kahn's algorithm, ensuring upstream inflows are resolved before downstream confluences.
- **Multi-Core & Cluster Parallelism**: Single simulations parallelize across CPU cores inside Rust via Rayon (independent HRU columns, D8 overland level-set waves, aquifer columns, lateral Darcy edges, and reach DAG level sets) with bit-for-bit determinism. Native `model.run_batch()` executes parameter ensembles across cores sharing zero-copy forcing arrays, `drip.set_num_threads()` / `num_threads` prevents oversubscription, and full `pickle` support on `Model` and `ModelConfig` enables distributed execution on Dask, Ray, PySpark, and `multiprocessing` clusters.
- **Mass Conservation Guarantee**: Storage across all states (canopy, snow liquid/solid, vertical soil layers, aquifers, and reaches) is tracked every timestep. Balance errors are checked against floating-point tolerances ($\approx 10^{-12}\ \text{m}^3$).
- **Transparent Physics Verification**: Governing equations across ET (FAO-56 Penman-Monteith, Hargreaves, Priestley-Taylor), infiltration (USACE HEC-HMS, Mein-Larson Green-Ampt, VIC-3L, SWAT, Noah-MP Schaake, HBV, TOPMODEL), snowpack energy balance, vadose percolation (Brooks-Corey, Mualem–van Genuchten), Dupuit-Forchheimer Darcy groundwater, MODFLOW RIV exchange, Kinematic Wave, Muskingum-Cunge, and Level-Pool Weir/Orifice hydraulics are verified analytically alongside empirical USGS multi-gauge and NRCS SNOTEL benchmarks — see the [Verification & Validation Matrix](verification/overview.md).
- **Differentiable Parameter Estimation**: Includes a pure-Rust tensor backend (`candle-core`) with smooth surrogates for discontinuous thresholds. You can train a neural network to predict distributed physical parameters directly from basin geomorphic attributes using multi-gauge loss functions.
- **Config-Driven Workflows**: Build, calibrate, and evaluate distributed basins using declarative TOML/JSON configs, with automated data connectors for USGS NWIS streamflow, Open-Meteo weather reanalysis, and EPA NHDPlus hydrography.

---

## Quick Example

```python
import numpy as np
import drip

# Configure physical formulations
config = drip.ModelConfig(
    snow="temp_index",
    infiltration="vic_variable_infiltration",
    groundwater="unconfined_water_table",
    stream_aquifer="riverbed_conductance",
    routing="muskingum_cunge",
    dt_seconds=86400.0,
)

model = drip.Model(config)

# Synthetic weather forcing: 6 daily steps
precip_mm = np.array([0.0, 18.0, 42.0, 12.0, 1.0, 0.0])
temp_c = np.array([14.0, 9.0, 6.0, 8.0, 12.0, 15.0])

# Run simulation (compiled Rust core releases Python GIL)
results = model.run(precip_mm, temp_c)

print("Streamflow (m³/s):", results["streamflow_m3_s"])
print("Mean SWE (mm):", results["mean_swe_mm"])
print("Water balance error (m³):", results["cumulative_balance_error_m3"])
```

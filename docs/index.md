---
title: drip — Modular Hydrology Engine
hide:
  - navigation
  - toc
---

Hydrological modeling usually forces a trade-off between fast lumped models that gloss over watershed structure and distributed physics models that are slow to configure and run. `drip` lets you swap individual process formulations—snow, canopy, infiltration, groundwater, and channel routing—within a single model structure so you can test physical assumptions without rewriting your workflow.

Every timestep audits the full water balance ($\Delta S = P - \text{ET} - Q_{\text{out}} \pm \epsilon$), and simulations run across multiple CPU cores so multi-year calibrations and scenario ensembles finish in seconds rather than hours.

<div class="ob-grid ob-grid--2">
  <a class="ob-card" href="getting-started/">
    <span class="ob-card__title">Getting started</span>
    <p class="ob-card__desc">Install with <code>uv</code>, run a single-catchment model, or connect subbasins into a routed river network.</p>
    <span class="ob-card__link">Read quickstart</span>
  </a>
  <a class="ob-card" href="concepts/presets/">
    <span class="ob-card__title">Physics and model presets</span>
    <p class="ob-card__desc">Start from standard setups for HEC-HMS, VIC, WRF-Hydro, SWAT, TOPMODEL, HBV, or Wflow SBM, or mix stages freely.</p>
    <span class="ob-card__link">Browse presets</span>
  </a>
  <a class="ob-card" href="verification/overview/">
    <span class="ob-card__title">Verification and benchmarks</span>
    <p class="ob-card__desc">Analytical equation checks, USACE HEC-HMS replication, and Utah 1 km snowpack and streamflow validation.</p>
    <span class="ob-card__link">View benchmarks</span>
  </a>
  <a class="ob-card" href="guides/declarative-config/">
    <span class="ob-card__title">Config files and scaling</span>
    <p class="ob-card__desc">Drive runs from TOML or JSON configs with live USGS, Open-Meteo, and NHDPlus data, or scale gridded runs with xarray and Dask.</p>
    <span class="ob-card__link">Explore config guide</span>
  </a>
</div>

## How water moves through a simulation

Each timestep routes water from precipitation and energy forcing through vegetation, snowpack, soil layers, aquifers, and river reaches, tracking storage at every stage.

```mermaid
flowchart TD
    Atmosphere["Atmospheric Forcing<br/>(P, T, Solar, Wind, RH)"]
    RainSnow{"Rain / Snow Split<br/>Threshold | Linear Ramp | Wet Bulb"}
    Canopy["Canopy Interception<br/>Bucket | Rutter | Gash"]
    Snowpack["Snowpack Accumulation & Melt<br/>Temp-Index | Temp-Index + Rad | 2-Layer Energy Balance | HBV Snow"]
    ET["Evapotranspiration<br/>Penman-Monteith | Priestley-Taylor | Hargreaves"]
    Infiltration{"Infiltration & Surface Runoff<br/>VIC b-Curve | Green-Ampt | Curve Number | Richards 1D | Schaake | Wflow SBM"}
    Transform["Overland Runoff Transform<br/>SCS UH | Clark UH | SWAT Surlag | Kinematic Wave | Passthrough"]
    Percolation["Vadose Zone Percolation<br/>Brooks-Corey | Van Genuchten | Linear Bucket | Wflow SBM"]
    Interflow["Interflow / Baseflow<br/>ARNO | TOPMODEL | Linear Reservoir | Power Law | Wflow SBM"]
    Aquifer["Groundwater Aquifer<br/>Unconfined Table | Karst Dual-Porosity | Non-linear Power Law | Wflow SBM"]
    Darcy["2D Lateral Darcy Subsurface<br/>DarcyNetwork | Isolated"]
    StreamAquifer{"Stream-Aquifer Exchange<br/>One-Way Gaining | Riverbed Conductance"}
    Routing["River Network Routing<br/>Muskingum-Cunge | Kinematic Wave | Muskingum | Level-Pool Reservoir"]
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

## What `drip` handles

<div class="ob-features">
  <div class="ob-feature">
    <h3>Swappable physical processes</h3>
    <p>Compare competing formulations—such as Green-Ampt versus VIC infiltration—without changing your input data, watershed layout, or scripts.</p>
  </div>

  <div class="ob-feature">
    <h3>Seven built-in model presets</h3>
    <p>Match established soil layering and default parameters for USACE HEC-HMS, VIC-3L, WRF-Hydro, SWAT, TOPMODEL, HBV-96, and Deltares Wflow SBM.</p>
  </div>

  <div class="ob-feature">
    <h3>Strict water balance accounting</h3>
    <p>Canopy, snowpack, multi-layer soils, aquifers, and river reaches are checked for mass continuity on every timestep so numerical drift never hides inside calibration.</p>
  </div>

  <div class="ob-feature">
    <h3>Parallel runs and cluster scaling</h3>
    <p>Multi-core execution in Rust accelerates individual watershed runs and calibration ensembles, with support for Dask, Ray, and chunked Zarr grids.</p>
  </div>

  <div class="ob-feature">
    <h3>Tested against textbooks and gauges</h3>
    <p>Core physics equations are verified against analytical solutions alongside multi-year USGS streamflow and NRCS SNOTEL benchmarks in the <a href="verification/overview/">verification matrix</a>.</p>
  </div>

  <div class="ob-feature">
    <h3>Notebooks, config files, and web data</h3>
    <p>Run from Python scripts or declarative TOML/JSON files (<code>drip-run</code>), with built-in loaders for USGS streamflow, Open-Meteo weather, and NHDPlus hydrography.</p>
  </div>
</div>

## Quick example

=== "Python"

    ```python
    import numpy as np
    import drip

    # Select physical formulations
    config = drip.ModelConfig(
        snow="temp_index",
        infiltration="vic_variable_infiltration",
        groundwater="unconfined_water_table",
        stream_aquifer="riverbed_conductance",
        routing="muskingum_cunge",
        dt_seconds=86400.0,
    )

    model = drip.Model(config)

    # 6 daily forcing steps
    precip_mm = np.array([0.0, 18.0, 42.0, 12.0, 1.0, 0.0])
    temp_c = np.array([14.0, 9.0, 6.0, 8.0, 12.0, 15.0])

    results = model.run(precip_mm, temp_c)

    print("Streamflow (m³/s):", results["streamflow_m3_s"])
    print("Mean SWE (mm):", results["mean_swe_mm"])
    print("Water balance error (m³):", results["cumulative_balance_error_m3"])
    ```

=== "CLI (`drip-run`)"

    ```bash
    # Install with uv
    uv add drip-hydrology

    # Print the full physics and parameter schema as JSON
    drip --schema

    # Run a distributed watershed workflow from TOML
    drip-run examples/paint_rock.toml
    ```

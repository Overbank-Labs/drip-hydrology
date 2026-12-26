---
title: drip — Modular Hydrology Engine
hide:
  - navigation
  - toc
---

Hydrological modeling often forces a trade-off: fast conceptual models with coarse approximations, or distributed physics models that are slow and difficult to configure. `drip` provides a modular engine where you configure twelve physical processes across a watershed—with per-HRU overrides for infiltration and overland transform, and per-reach overrides for channel and reservoir routing.

The numerical core is compiled in Rust to enforce thread safety and strict mass conservation ($\Delta S = P - \text{ET} - Q_{\text{out}} \pm \epsilon$). Simulation routines release Python's GIL, letting calibration loops and ensemble runs scale across CPU cores and cluster workers.

<div class="ob-grid ob-grid--2">
  <a class="ob-card" href="getting-started/">
    <span class="ob-card__eyebrow">Quickstart</span>
    <span class="ob-card__title">Getting Started</span>
    <p class="ob-card__desc">Install with <code>uv</code>, run a single-catchment simulation, or build a multi-subbasin distributed DAG in minutes.</p>
    <span class="ob-card__cta">Start building <span class="ob-card__arrow" aria-hidden="true">&rarr;</span></span>
  </a>
  <a class="ob-card" href="concepts/presets/">
    <span class="ob-card__eyebrow">Canonical Architectures</span>
    <span class="ob-card__title">Physics &amp; Model Presets</span>
    <p class="ob-card__desc">Replicate HEC-HMS, VIC-3L, WRF-Hydro, SWAT, TOPMODEL, HBV-96, and Deltares Wflow SBM—or mix stages freely.</p>
    <span class="ob-card__cta">Explore presets <span class="ob-card__arrow" aria-hidden="true">&rarr;</span></span>
  </a>
  <a class="ob-card" href="verification/overview/">
    <span class="ob-card__eyebrow">Scientific Trust</span>
    <span class="ob-card__title">Verification &amp; Validation</span>
    <p class="ob-card__desc">Closed-form analytical checks, mass balance audits, USACE HEC-HMS equivalence, and Utah 1 km SNOTEL benchmarks.</p>
    <span class="ob-card__cta">Inspect benchmarks <span class="ob-card__arrow" aria-hidden="true">&rarr;</span></span>
  </a>
  <a class="ob-card" href="guides/declarative-config/">
    <span class="ob-card__eyebrow">Operational Workflows</span>
    <span class="ob-card__title">Declarative Config &amp; Cloud I/O</span>
    <p class="ob-card__desc">Drive runs with TOML/JSON (<code>drip-run</code>), live USGS/NHDPlus/Open-Meteo connectors, chunked Zarr, and Dask/Ray.</p>
    <span class="ob-card__cta">Read config guide <span class="ob-card__arrow" aria-hidden="true">&rarr;</span></span>
  </a>
</div>

## Twelve-Stage Hydrological Pipeline

Every timestep executes a modular operator-splitting chain from atmospheric forcing to basin discharge, auditing water storage across canopy, snow, multi-layer soil, groundwater aquifers, and river reaches.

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

## Design Principles

<div class="ob-grid ob-grid--3">
  <div class="ob-card">
    <div class="ob-card__icon" aria-hidden="true">
      <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M3 14c4-6 8-6 12 0"/><path d="M8 19c4-6 8-6 12 0" opacity="0.55"/></svg>
    </div>
    <div class="ob-card__title">Process Modularity</div>
    <p class="ob-card__desc">Twelve interchangeable process stages. Test competing physical hypotheses—such as Green-Ampt versus VIC variable infiltration—without changing model structure or file formats.</p>
  </div>

  <div class="ob-card">
    <div class="ob-card__icon" aria-hidden="true">
      <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="6" cy="6" r="2.5"/><circle cx="18" cy="6" r="2.5"/><circle cx="12" cy="18" r="2.5"/><path d="M7.5 8l3.5 7.5M16.5 8L13 15.5"/></svg>
    </div>
    <div class="ob-card__title">Topological DAG &amp; Multi-Core Scaling</div>
    <p class="ob-card__desc">River networks execute in Kahn level sets across Rayon threads with bit-for-bit determinism. Native <code>run_batch()</code> runs multi-core ensembles, and full <code>pickle</code> support scales across Dask, Ray, and PySpark.</p>
  </div>

  <div class="ob-card">
    <div class="ob-card__icon" aria-hidden="true">
      <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 3v18M5 8h14M6 8l-2 6h4l-2-6zM18 8l-2 6h4l-2-6z"/></svg>
    </div>
    <div class="ob-card__title">Strict Mass Conservation</div>
    <p class="ob-card__desc">Storage across canopy, snowpack, multi-layer soil columns, aquifers, and reaches is audited every timestep against floating-point tolerances (&approx; 10<sup>&minus;12</sup> m&sup3;).</p>
  </div>

  <div class="ob-card">
    <div class="ob-card__icon" aria-hidden="true">
      <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M4 19h16M6 15l4-5 4 3 4-7"/></svg>
    </div>
    <div class="ob-card__title">Four-Tier Verification</div>
    <p class="ob-card__desc">Closed-form analytical checks (FAO-56, Mein-Larson Green-Ampt, VIC-3L, Dupuit-Forchheimer Darcy, MODFLOW RIV, Muskingum-Cunge) paired with empirical USGS and NRCS SNOTEL benchmarks in the <a href="verification/overview/">Verification Matrix</a>.</p>
  </div>

  <div class="ob-card">
    <div class="ob-card__icon" aria-hidden="true">
      <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><rect x="3" y="4" width="7" height="7" rx="1.5"/><rect x="14" y="4" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/></svg>
    </div>
    <div class="ob-card__title">Classic Model Presets</div>
    <p class="ob-card__desc">Pre-configured stage combinations, soil layering, and parameter defaults for USACE HEC-HMS, UW VIC-3L, NCAR WRF-Hydro, USDA SWAT, TOPMODEL, SMHI HBV-96, and Deltares Wflow SBM.</p>
  </div>

  <div class="ob-card">
    <div class="ob-card__icon" aria-hidden="true">
      <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 4v16M4 12h16M7 7l10 10M17 7L7 17" opacity="0.4"/><circle cx="12" cy="12" r="4"/></svg>
    </div>
    <div class="ob-card__title">Differentiable Physics &amp; AI Tooling</div>
    <p class="ob-card__desc">Optional pure-Rust Candle autograd backend for multi-gauge neural regionalization, automated hydrograph diagnostics, and a stdio MCP server (<code>drip-mcp</code>) for agentic modeling workflows.</p>
  </div>
</div>

## Quick Example

=== "Python API"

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

=== "Declarative CLI (`drip-run`)"

    ```bash
    # Install with uv
    uv add drip-hydrology

    # Inspect complete physics & parameter catalog as JSON
    drip --schema

    # Run a distributed watershed workflow from TOML
    drip-run examples/paint_rock.toml
    ```

<div class="ob-cta bg-overbank">
  <div>
    <h2 class="ob-cta__title">Ready to model your first watershed?</h2>
    <p class="ob-cta__desc">Start with a lumped preset, wire up NHDPlus subbasins, or run 1 km gridded simulations across multi-core hardware.</p>
  </div>
  <div class="ob-cta__actions">
    <a class="ob-btn ob-btn--primary" href="getting-started/">Read Getting Started</a>
    <a class="ob-btn ob-btn--secondary-dark" href="https://github.com/Overbank-Labs/drip-hydrology" target="_blank" rel="noopener">View on GitHub</a>
  </div>
</div>

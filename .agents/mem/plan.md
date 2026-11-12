# High-Level Project Plan & Roadmap

## 1. Vision & Core Objectives
`drip` is a high-performance, modular, physically-based hydrology engine written in Rust with Python bindings. It bridges the gap between classic hydrological models (VIC, HEC-HMS, HBV, SWAT, TOPMODEL, WRF-Hydro) and modern data science / machine learning workflows by providing:
- Zero-copy NumPy integration and GIL-released multi-threaded simulation.
- Strict domain-wide mass conservation audits ($\Delta S = P - \text{ET} - Q_{\text{out}} \pm \epsilon$).
- Native 2D raster grid modeling with cell-to-cell D8 kinematic-wave cascades and stream reach DAG routing.
- Differentiable physics via Candle for neural parameter regionalization.
- Automated web ingestion (EPA NHDPlus, USGS NWIS, GridMET, NRCS SNOTEL, Open-Meteo).

---

## 2. Milestones Completed

- [x] **Core Physics Engine (`crates/drip-core`)**:
  - Modular formulations across rain/snow partitioning, canopy interception, snow accumulation/melt, evapotranspiration, infiltration, vadose percolation, baseflow, overland transform, lateral Darcy groundwater, bi-directional stream-aquifer exchange, and DAG reach routing.
  - Strict mass balance verification on every step ($\epsilon < 10^{-4}\text{ m}^3$).
- [x] **HEC-HMS Full Replication & Equivalence**:
  - Implemented SCS Unit Hydrograph (interpolated from standard NRCS 484 dimensionless table), Clark Unit Hydrograph ($T_c, R$), and Custom discrete UH.
  - Implemented Initial & Constant loss, continuous cumulative SCS Curve Number loss, and directly connected impervious area (`impervious_fraction`).
  - Implemented classic Muskingum routing ($K, X$), inline Level-Pool reservoir routing (coupled spillway weir + orifice, and Modified Puls table), and reach flow diversions with cycle-checked DAG level sets.
  - Implemented synthetic design storm hyetographs (`drip.design_storm` for SCS Type I, IA, II, III and alternating block).
  - Validated exact mathematical equivalence against USACE HEC-HMS benchmarks ($R^2 = 1.000000$, $\text{NSE} = 0.999995$).
- [x] **Canonical Model Presets (`hec_hms`, `vic`, `wrf_hydro`, `swat`, `topmodel`, `hbv`)**:
  - Added `ModelPreset` enum and automated configuration of physics stages, canonical soil layering, and literature-standard parameter defaults.
  - Added specific physics: Noah-MP Schaake infiltration (`noah_mp_schaake`, `noah_refkdt`), SWAT continuous soil-water CN (`swat_curve_number`), SWAT travel-time percolation (`swat_storage_routing`), SWAT overland lag (`swat_surface_lag`, `swat_surlag`), TOPMODEL variable contributing area (`topmodel_saturation`), and HBV power-law soil routine (`hbv_beta`).
  - Added `drip.presets()` discovery catalog and CLI `--preset` support.
- [x] **Sub-Grid Land Cover Heterogeneity & Mosaic Discretization**:
  - Partitioned grid cells / subbasins into fractional land cover tiles (`forest`, `grassland`, `cropland`, `urban`, `bare_soil`, `wetland`).
  - Added layer-specific root density distributions (`root_fractions`) in `HruParams` and `physics/et.rs` for realistic vertical transpiration extraction.
  - Aggregated multi-HRU lateral runoff and deep percolation recharge into shared grid-cell reaches and aquifers with exact area weighting.
- [x] **2D Raster Grid Modeling & Kinematic Wave Overland Cascade**:
  - Added native 2D raster grid representation with `[T, y, x]` array inputs and outputs (`drip.create_grid_model`).
  - Implemented implicit kinematic wave overland sheet flow (`TransformOption::KinematicWave`) solved via Newton-Raphson.
  - Implemented cell-to-cell D8 overland routing cascade enabling upslope runoff re-infiltration into downslope pervious cells.
  - Implemented in-place land-cover change evaluation (`drip.apply_land_cover`) with canonical profile roughness and phenology updates.
  - Supported gridded declarative TOML configs (`[domain] type = "grid"`) and 3D NetCDF forcing ingestion.
- [x] **Dynamic Monthly Vegetation Phenology (LAI & Albedo)**:
  - Added 12-month LAI and albedo parameter arrays (`monthly_lai`, `monthly_albedo`).
  - Scaled maximum canopy storage dynamically with monthly LAI, draining senescent foliage throughfall while strictly preserving mass continuity.
  - Dynamic albedo solar absorption in Priestley-Taylor / Penman-Monteith, and Beer-Lambert canopy extinction ($f_{\text{veg}} = 1 - e^{-0.5 \cdot LAI}$) for partitioning soil evaporation vs plant transpiration.
- [x] **PyO3 Python Bindings (`crates/drip-py`)**:
  - Zero-copy 1D, 2D, and 3D array inputs/outputs.
  - Multi-catchment distributed model builder (`create_distributed_model`) and 2D gridded model builder (`create_grid_model`).
  - Fast calibration execution mode (`return_grids=False`).
- [x] **Benchmarks & Case Studies**:
  - HEC-HMS exact replication and synthetic hydrograph verification (`tests/test_hms_verification.py`, `examples/verify_hms_replication.py`).
  - Paint Rock River lumped calibration (USGS 03574500): fixed aquifer area scaling and initial storage shock, improving KGE from `-8.807` to `0.615` (NSE `0.426`, PBIAS `+3.6%`).
  - Paint Rock River multi-subbasin distributed modeling: indexed parameter setting (`<param>_<idx>`) and 2D Darcy groundwater connections, reaching KGE `0.669`, NSE `0.483`, $r = 0.708$, PBIAS `+0.3%`.
  - Exact NHDPlus hydrography extraction via EPA/USGS REST API (`extract_nhd_hydrography.py`): retrieved 10 official HUC-12 catchment boundary polygons and 141 surveyed stream reaches with measured slopes and lengths, improving routing NSE to `0.542` and $r = 0.741$.
  - Multi-gauge simultaneous calibration: joint optimization on headwater gauge USGS 03574100 (Estill Fork - Reach 2) and outlet gauge USGS 03574500 (Woodville - Reach 9), achieving Estill Fork KGE `0.491` and Woodville KGE `0.610` (NSE `0.515`) in 1.36s.
  - Structural physics hypothesis ensemble: evaluated and calibrated 5 distinct model architectures on Paint Rock River, confirming Karst Dual-Porosity + VIC + Muskingum as the top-ranking configuration (KGE `0.656`, NSE `0.516`).
  - Differentiable neural-physics parameter estimation ($\delta\text{-drip}$): pure Rust Candle autograd engine, numerically stable softplus, continuous VIC partial-area saturation curve, and multi-gauge `AdamW` training (`examples/neural_paint_rock.py`) achieving Estill Fork KGE `0.626` and Woodville KGE `0.478` (NSE `0.477`).
  - Modularized differentiable physics: generalized `DiffDripModel` and `NeuralTrainer` to accept `ModelConfig` across all 8 process stages.
  - Utah Lake, Provo, and Spanish Fork 1 km 2D gridded VIC simulation (WY 2020–2024, GridMET NetCDF, SNOTEL SWE verification, and physical diversion modeling).
- [x] **Declarative Configuration Engine & CLI (`drip-run`)**:
  - Added declarative TOML/JSON model building and pipeline execution (`drip.build_from_config`, `drip.run_from_config`, `drip.load_config`).
  - Automated data source connectors for local CSV/GeoJSON tables, gridded NetCDF (via lazy `xarray`), synthetic design storms (`drip.design_storm`), and live web services (USGS NWIS, Open-Meteo archive weather, EPA NHDPlus REST services).
  - VIC mosaic land cover (`land_covers`) × snow/elevation bands (`elevation_bands`) subbasin discretization with environmental temperature lapsing.
  - Automatic reach DAG connectivity deduction from GIS topological nodes (`fromnode` / `tonode`).
  - Target gauge reach evaluation and DDS calibration directly from config.
  - Zero-code CLI runner `drip-run` registered in `pyproject.toml`.
- [x] **Comprehensive Documentation Suite (Material for MkDocs)**:
  - Configured Material for MkDocs (`mkdocs.yml`) with KaTeX mathematical typesetting, native Mermaid.js flowcharts, and `mkdocstrings` Python API autodoc.
  - Authored complete 17-page documentation suite across Core Concepts, Physics Reference (all 12 stages), User Guides (declarative config, distributed modeling, calibration/signatures, differentiable physics, AI/MCP), Case Studies (Paint Rock River, USACE HEC-HMS replication), and Reference (API, parameter catalog, CLI).
  - Formatted and edited all content in Kel Markert's voice (pragmatic-academic builder, direct tone, eliminating AI slop/puffery).
  - Verified with `mkdocs build --strict` and added `docs` optional dependency in `pyproject.toml`.
- [x] **Deltares Wflow.jl Land Hydrology SBM Model & Presets (`wflow_sbm` / `wflow`)**:
  - Implemented complete Wflow SBM physics suite: Gash analytical interception (`CanopyOption::Gash`) and sub-daily simplified Rutter (`CanopyOption::ModifiedRutter`) with LAI climatology.
  - Implemented HBV-96 snow module (`SnowOption::HbvSnow`) with dry snow / liquid pore water retention, refreezing ($s_{\text{refreeze}} = 0.05$), and liquid water holding capacity ($s_{\text{whc}} = 0.10$).
  - Implemented HBV-light glacier module with grid cell glacier fraction ($f_{\text{glacier}}$), glacier ice storage (`glacier_store_mm`), snow-to-ice conversion ($g_{\text{snow to ice}}$), and degree-day glacier melt ($g_{\text{ddf}}$).
  - Implemented Feddes root water uptake reduction function ($\alpha(h)$ with $h_1, h_2, h_3(T_p), h_4$), dynamic $h_3(T_p)$ interpolation, Brooks-Corey suction head $h(\theta)$, and sigmoid wet roots transpiration.
  - Implemented SBM infiltration with compacted/non-compacted areas, soil temperature dynamics ($T_{\text{soil}}^t = T_{\text{soil}}^{t-1} + w_{\text{soil}}(T_{\text{air}} - T_{\text{soil}}^{t-1})$), and frozen soil infiltration reduction ($f_{\text{frozen}}$).
  - Implemented SBM multi-layer Brooks-Corey percolation with exponential and exponential-constant $K_{\text{sat}}(z)$ depth profiles.
  - Implemented SBM saturated zone tracking with water table depth, Zammouri/Wang capillary rise, saturated zone leakage ($L_{\text{max}}$), and Topog_SBM lateral kinematic wave baseflow.
  - Implemented water demand and irrigation: non-irrigation gross/net demand with return flow ($f_{\text{return}} = 1 - d_{\text{net}} / d_{\text{gross}}$), non-paddy irrigation (depletion below $h_3$), and paddy irrigation ($h_{\text{min}}, h_{\text{opt}}, h_{\text{max}}$).
  - Registered `ModelPreset::WflowSbm` (with alias `"wflow"` / `"wflow_sbm"`), standard 4-layer soil column (`[0.05, 0.05, 0.30, 0.80]` m), and calibration parameter catalog.
  - Verified with strict mass conservation ($\epsilon < 10^{-4}\text{ m}^3$) across all unit and integration tests.
- [x] **Stabilization, Architectural Parity & Single-Surface Consolidation**:
  - Unified parameter registry driven by declarative macros across Rust (`types.rs`, `schema.rs`), PyO3 (`crates/drip-py/src/lib.rs`), and Python (`python/drip/__init__.py`).
  - Pruned dead fields from `HruParams` while retaining `elevation_m` metadata; added `set_array_param` for vector parameters.
  - Snapshotted initial model conditions in `DripModel`, restoring them alongside `elapsed_seconds = 0.0` on `reset()`.
  - Bounded differentiable surrogate (`δ-drip`): strict validation failing fast on unsupported stages, removed the `* 0.98` reach attenuation to enforce mass-conserving routing ($w_{\text{in}} + w_{\text{prev}} = 1.0$), wired all 8 parameter slots (`DIFF_PARAM_NAMES`), and replaced upper storage `.clamp()` truncation with smooth overflow spills.
  - Open-boundary mass audit: explicitly tracked external inflows, out-of-basin reach diversions, and deep aquifer leakage in `StepOutput` and `SimulationOutput`; fixed Wflow paddy ET/double-injection, SBM leakage accounting, non-irrigation return flow, and star Darcy multi-edge flow limiter.
  - Retired `crates/drip-cli` from Cargo workspace, making Python + `drip-run` the sole user surface; added `--schema` / `--help` CLI options and registered `drip` console script alias.
  - Moved `scipy` out of core dependencies into `[project.optional-dependencies] geo`.
  - Upgraded `drip-mcp` server to support `drip_run_workflow` declarative pipeline execution with unit test coverage.
  - Supported multi-worker parallel calibration via `workers: int` in `drip.ai.calibrate` using `ThreadPoolExecutor` and zero-overhead `model.clone()`.
  - Added fast offline GitHub Actions CI workflow (`.github/workflows/ci.yml`).

---

## 3. Active & Upcoming Milestones

### Active / Near-Term
- [ ] **Sub-Daily Diurnal Routing**:
  - Add native sub-daily timestep stepping (1-hour, 3-hour) to resolve diurnal freeze-thaw snowmelt cycles and convective summer monsoon flash floods.
- [ ] **Dynamic Water Management Rules**:
  - Expand `ReachParams` to support time-varying operational schedules for transbasin transfers (e.g., Central Utah Project Strawberry Tunnel seasonal deliveries) and reservoir release curves.
- [ ] **Automated Multi-Gauge DDS Spatial Optimization**:
  - Provide a high-level Python API function to calibrate spatial parameter grids (`b_grid`, `tc_grid`, `r_grid`) across multi-gauge reach DAGs in a single call.

### Long-Term / Production
- [ ] **Cloud-Native Data Streaming**:
  - Direct Zarr / Cloud-Optimized GeoTIFF (COG) streaming for meteorological inputs and parameter rasters.
- [ ] **Coupled 2D Hydrodynamic Surface Inundation**:
  - Option to couple 1D reach DAG routing with 2D overland shallow-water floodplain spreading.

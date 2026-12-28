# Key Architectural & Modeling Decisions

This file records the rationale behind key engineering and hydrological modeling decisions in `drip-model`. Any new design choice or structural pivot must be documented here with its justification.

---

## 1. Rust Engine with PyO3 Bindings & GIL Release
- **Decision**: Implement the core simulation physics, state transitions, and routing algorithms in Rust (`crates/drip-core`), exposing zero-copy NumPy bindings via PyO3 (`crates/drip-py`).
- **Rationale**:
  - *Speed & Concurrency*: Releasing Python's GIL during `model.run()` allows multi-threaded basin evaluations and fast calibration loops (e.g., 2,192 daily steps across 7,258 1 km cells runs in ~30–38 seconds).
  - *Strict Mass Conservation*: Rust's static typing and ownership model make it straightforward to enforce strict mass balance accounting ($\Delta S = P - \text{ET} - Q_{\text{out}} \pm \epsilon$) across every column without memory leaks or race conditions.
  - *Zero-Copy Interoperability*: Native C-memory views of NumPy arrays allow seamless passing of large 3D meteorological grids (`[T, ny, nx]`) into Rust without duplicating memory.

---

## 2. In-Process Differentiable Neural Engine via Candle
- **Decision**: Use Hugging Face's `candle-core` and `candle-nn` in Rust for neural parameter estimation instead of PyTorch or TensorFlow.
- **Rationale**:
  - Avoids heavy external C++ runtimes, CUDA dependencies, and Python-process round-trips.
  - Differentiable physics and AdamW neural training execute in a single compiled Rust binary with thread safety.

---

## 3. Preserving GridMET Topographic Downscaling (No Redundant Lapse Rates)
- **Decision**: Do not apply manual $-6.2^\circ\text{C/km}$ temperature lapse rate corrections on top of GridMET meteorological datasets.
- **Rationale**:
  - GridMET is created by interpolating daily weather against PRISM 30-year high-resolution (800 m / 4 km) topographic normals, which already embed elevation lapse rates.
  - Applying an additional $-6.2^\circ\text{C/km}$ adjustment double-lapsed the mountains, artificially chilling high alpine peaks by up to $-10^\circ\text{C}$ and delaying simulated snowmelt by nearly two months. Direct bilinear interpolation preserves physically accurate mountain temperatures and snowmelt timing.

---

## 4. Fast Gridded Calibration Mode (`return_grids=False`)
- **Decision**: Provide an optional boolean `return_grids: bool = True` to `Model.run()` that skips allocating and reshaping seven 3D `[T, ny, nx]` numpy arrays (`et_mm`, `swe_mm`, `soil_moisture`, etc.) on every step.
- **Rationale**:
  - On a 1 km grid (7,258 active cells × 2,192 days), allocating 15.9 million cells across 7 fields consumes ~750 MB of memory allocation and reshaping overhead per candidate run.
  - During DDS calibration, only `reach_streamflow_m3_s` (`[T, N_reach]`) and basin averages are needed to compute objective functions. Disabling 3D grid allocation reduces candidate evaluation time by ~50–60%.

---

## 5. Parameterizing Physical Infrastructure (Flumes & Transbasin Transfers)
- **Decision**: Explicitly represent upstream physical diversions and transbasin inflows in reach routing rather than forcing natural precipitation-runoff parameters to compensate.
- **Rationale**:
  - *American Fork*: Upstream Pacificorp flume diversion diverts up to 60 cfs (~1.7 m³/s), which accounts for 60–80% of low-flow discharge in dry years (WY 2020–2022). Modeling the flume diversion improved full 5-year KGE from $0.246$ to $0.892$ ($r = 0.901$).
  - *Spanish Fork*: Carries an artificial July–September plateau of ~8–11 m³/s of imported Colorado River basin water via the Strawberry Valley Project / CUP tunnels. Natural rainfall-runoff models cannot generate summer flow without rain; accounting for the transbasin schedule prevents distorting natural baseflow and infiltration parameters.

---

## 6. Temperature-Index Snowpack over Complex 2-Layer Energy Balance for Daily Modeling
- **Decision**: Use temperature-index snow formulations (`temp_index` or `temp_index_rad`) with calibrated cold content retention for daily mountain snowpack modeling.
- **Rationale**:
  - At daily timesteps, energy balance equations aggregate daytime peak radiation and nighttime sub-zero temperatures into a single mean value. Warm winter afternoons ($T = +2^\circ\text{C}$) prematurely melt the pack in February if diurnal cold content is not retained.
  - Calibrated temperature-index formulation produces superior correlation ($r \ge 0.92\text{–}0.985$) and NSE ($0.85\text{–}0.93$) against NRCS SNOTEL stations across all 5 water years.

---

## 7. Clark Unit Hydrograph for Overland Transform in Mountain Basins
- **Decision**: Use Clark unit hydrograph (`tc_hours`, `clark_r_hours`) for overland transform in gridded mountain basins rather than instantaneous passthrough.
- **Rationale**:
  - Instantaneous cell-to-reach routing creates unrealistically sharp 1-day spikes and excessive variability ($\alpha \approx 2.0\text{–}2.5$) in steep topography.
  - Clark attenuation ($t_c \approx 6\text{–}24\text{ h}$, $R \approx 12\text{–}48\text{ h}$) smooths hillslope delivery into realistic channel hydrographs matching observed rising limbs and snowmelt peak widths.

---

## 8. Cumulative Event Accounting for SCS Curve Number Infiltration
- **Decision**: Track `event_precip_mm` in `HruState` and evaluate Curve Number incremental runoff as $\Delta Q = Q(P_{\text{cum}}) - Q(P_{\text{cum, prev}})$.
- **Rationale**:
  - The empirical SCS Curve Number equation ($Q = (P - I_a)^2 / (P - I_a + S)$) is non-linear and parameterized on cumulative storm precipitation. Evaluating it purely on incremental timestep precipitation ($\Delta P$) prevents runoff from ever triggering if rainfall arrives in sub-daily increments below $I_a$, destroying storm runoff volume. Tracking cumulative event rainfall reproduces the exact continuous event loss accounting of HEC-HMS and TR-55.

---

## 9. Tabulated NRCS 484 Dimensionless Ordinates for Unit Hydrograph Equivalence
- **Decision**: Interpolate the standard 33-point NRCS 484 dimensionless curvilinear hydrograph table directly in `physics/transform.rs` rather than an analytical gamma approximation.
- **Rationale**:
  - While continuous gamma functions approximate the shape well ($r \approx 0.997$), engineering hydrology standards (HEC-HMS, TR-55, NEH-4) require exact numerical agreement with the published 484 table ordinates. Direct piecewise linear interpolation brings the unit hydrograph comparison with HEC-HMS to machine precision ($10^{-15}\text{ mm}$).

---

## 10. Isolating Infiltration Drainage in Event Benchmarks (`Baseflow: None`)
- **Decision**: In HEC-HMS event benchmarks, isolate deep percolation using `groundwater="linear_reservoir"` with `baseflow_k=0.0`, and initialize reaches with `initial_reach_flow_m3_s=0.0`.
- **Rationale**:
  - In HEC-HMS event mode with `Baseflow: None`, all infiltrated water ($F = P - P_e$) is treated as a permanent loss from the channel system. In `drip`'s continuous multi-layer soil engine, infiltrated water naturally percolates into the vadose zone. If `groundwater="passive"` is active, that percolation immediately drains as baseflow into the reach, inflating the hydrograph tail by ~2 m³/s. Disabling reach baseflow coupling reproduces the exact "Baseflow: None" event assumption.

---

## 11. Pre-Canned Model Presets Architecture (`ModelPreset`)
- **Decision**: Bundle both physics stage choices (`ModelConfig`) and canonical soil layer profiles / literature parameter defaults in `DripModel::from_preset()`.
- **Rationale**:
  - Hydrological models are not just different equations; they use fundamentally different vertical discretizations (e.g. Noah-MP requires 4 layers `[0.1, 0.3, 0.6, 1.0]`m, VIC requires 3 layers `[0.1, 0.3, 1.5]`m, SWAT requires 4 layers `[0.05, 0.25, 0.7, 1.0]`m). Providing automated presets (`hec_hms`, `vic`, `wrf_hydro`, `swat`, `topmodel`, `hbv`) allows users to instantiate canonical architectures in a single call without manual parameter and layer boilerplate.

---

## 12. Sub-Grid Mosaic Tile Aggregation to Shared Grid-Cell Reach and Aquifer
- **Decision**: Expand subbasin land-cover tiles into separate HRUs with distinct root profiles and canopy capacities, but aggregate deep recharge and lateral runoff into the shared grid-cell reach and aquifer using area weighting.
- **Rationale**:
  - In macroscale models like VIC and SWAT, sub-grid heterogeneity (vegetation, imperviousness) governs local surface energy/water balance, but underlying groundwater aquifers and stream channels operate at the larger cell/reach scale. Aggregating fluxes at the aquifer and reach boundary accurately captures mosaic heterogeneity while preserving physical continuity.

---

## 13. Beer-Lambert Canopy Extinction for Dynamic Monthly Phenology
- **Decision**: Partition potential evapotranspiration into direct topsoil evaporation and root-zone plant transpiration using Beer-Lambert canopy light extinction ($f_{\text{veg}} = 1 - e^{-0.5 \cdot LAI}$) driven by dynamic monthly LAI.
- **Rationale**:
  - Standard Land Surface Models (CLM, Noah-MP, VIC) modulate active transpiration surface by canopy cover. When crops or deciduous forests senesce in winter (low LAI), direct topsoil evaporation dominates; during summer peak LAI, dominant plant transpiration draws from deep soil layers according to root depth fractions. Scaling canopy storage capacity dynamically ($S_{\max} \propto LAI$) releases autumn foliage water strictly conserving mass balance.

---

## 14. Declarative Config Layer on Top of Existing Python API
- **Decision**: Implement declarative configuration resolution in Python (`python/drip/config.py`) using the standard library (`tomllib` / `json` / `csv` / `urllib.request`) layered directly on top of `drip.create_distributed_model()` and `drip.Model`, rather than introducing a parallel Rust config parser or external dependencies like `PyYAML`.
- **Rationale**:
  - *Zero Redundant Abstractions*: The existing Python API already accepts plain dictionaries for subbasins, reaches, and parameters. A Python-side data-source resolver transforms disparate table formats (CSV, GeoJSON, REST APIs) into standard API dictionaries without duplicating Rust data structures.
  - *Minimal Dependency Footprint*: Python 3.11+ provides native TOML parsing via `tomllib`, and JSON/CSV/urllib are standard library modules. This keeps `drip-hydrology` lightweight with zero mandatory external dependencies beyond NumPy and SciPy.

---

## 15. VIC Elevation Band Parameterization via Lapse-Shifted Snow Threshold (`snow_t_thresh_c`)
- **Decision**: Model temperature lapse rates across subbasin elevation bands by offsetting the HRU's degree-day rain/snow threshold `snow_t_thresh_c` by $+\Gamma \cdot (z_{\text{band}} - z_{\text{ref}}) / 1000.0$ rather than generating or storing distinct meteorological forcing series for each elevation band.
- **Rationale**:
  - For rain/snow partitioning and degree-day snowmelt, the lapsed air temperature condition $T_{\text{lapsed}} = T_{\text{air}} - \Delta T_{\text{lapse}} \le T_{\text{thresh, base}}$ is algebraically identical to $T_{\text{air}} \le T_{\text{thresh, base}} + \Delta T_{\text{lapse}}$.
  - Shifting the static physical threshold per band produces the exact numerical rain/snow split and melt dynamics while allowing all $K \times M$ HRUs to share a single 1D weather forcing vector, eliminating redundant array memory and multi-series forcing synchronization.

---

## 16. Automatic DAG Downstream Inference from GIS Topological Nodes (`fromnode` / `tonode`)
- **Decision**: Automatically resolve downstream reach indices in GeoJSON flowlines by matching reach `tonode` with downstream `fromnode` across features when `downstream` is not explicitly set.
- **Rationale**:
  - Hydrological GIS datasets (such as EPA NHDPlus and USGS Hydrography) publish stream segments with topological node identifiers (`fromnode`, `tonode`) rather than sequential 0-indexed reach integers. Automatically constructing the reach DAG from node matching allows users to feed raw GeoJSON flowlines directly into `drip` without manual GIS attribute editing.

---

## 17. Parameter Whitelisting via `VALID_HRU_PARAMS`
- **Decision**: Whitelist valid HRU parameter names when inheriting subbasin-level attributes, ignoring arbitrary GIS properties like `huc_12`, `comid`, `objectid`, or `lc_*`.
- **Rationale**:
  - GIS vector layers frequently bundle dozens of administrative, demographic, and spatial metadata columns. Unconditionally forwarding all numeric attributes to `model.set_param()` triggers `KeyError: Unknown parameter name` panics. Whitelisting ensures only valid hydrological parameters are propagated to the Rust simulation engine.

---

## 18. Material for MkDocs with KaTeX & Mermaid for Model Documentation
- **Decision**: Build the documentation site using Material for MkDocs (`mkdocs-material`) with client-side KaTeX math rendering, native Mermaid.js flowcharts, and `mkdocstrings[python]` API doc extraction.
- **Rationale**:
  - *Lightweight & Markdown-First*: Avoids complex Sphinx/MyST compilation stacks with heavy C dependencies while delivering fast static builds (`< 1` second).
  - *Crisp Governing Equations*: Mathematical formulas rendered via KaTeX are razor-sharp and accessible across all devices without raster image degradation.
  - *Visual Architecture & Workflow Diagrams*: Native Mermaid rendering allows hydrological pipelines, reach network DAGs, and entity relationships to be version-controlled directly as plain text.
  - *Unified Local & Remote Deployment*: Simple `mkdocs serve` for local preview and zero-overhead GitHub Pages deployment.

---

## 19. Pragmatic-Academic Voice & Elimination of AI Slop in Documentation
- **Decision**: Write all documentation in Kel Markert's professional persona (pragmatic-academic builder, direct tone, eliminating generic AI filler, throat-clearing, and marketing puffery).
- **Rationale**:
  - Technical documentation in scientific software must be precise, authoritative, and direct. Flowery language, buzzwords ("game changer", "cutting-edge", "delve"), and colon reveals distract from technical accuracy.
  - Framing topics through concrete physical principles, empirical benchmarks, and clear developer ergonomics serves researchers, engineers, and operational modelers far more effectively.

---

## 20. Native 3D `[T, y, x]` Array Interface for Gridded Modeling
- **Decision**: Accept 3D meteorological arrays `[T, ny, nx]` (or 1D broadcasted arrays `[T]`) and return 3D NumPy output grids `[T, ny, nx]` directly from `model.run()`, with inactive cells outside the watershed mask represented as `NaN`.
- **Rationale**:
  - Eliminates tedious flattening, index bookkeeping, and reshaping boilerplate for users.
  - Aligns natively with standard Python scientific and geospatial conventions (`xarray`, `rioxarray`, NetCDF, GeoTIFF).
  - Cleanly separates active watershed cells from background matrix while preserving the exact spatial raster coordinate geometry.

---

## 21. Unconditionally Stable Implicit Kinematic Wave for Overland Flow
- **Decision**: Formulate overland sheet flow using an implicit backward-Euler discretization of Manning's equation solved via Newton-Raphson iterations:
  $$h + \left(\frac{\Delta t \sqrt{S_0}}{100 L n_{\text{ov}}}\right) h^{5/3} = h_{\text{avail}}$$
- **Rationale**:
  - Explicit overland routing is severely constrained by the Courant-Friedrichs-Lewy (CFL) stability criterion ($\Delta t \le \Delta x / v$). On high-resolution cells ($\Delta x \sim 10\text{--}100\text{ m}$), explicit schemes require sub-second or 10-second timesteps, which destroys computational performance on multi-year daily or hourly catchment runs.
  - The implicit formulation is unconditionally stable for any grid resolution ($\Delta x$) and timestep ($\Delta t$), converging in 5–8 Newton iterations while strictly preserving water mass continuity to machine precision ($10^{-14}\text{ mm}$).

---

## 22. D8 Topological Overland Run-On Cascade & Re-Infiltration
- **Decision**: Sort overland cells into topological upslope-to-downslope order using Kahn's algorithm, route overland runoff $q_{\text{ov, out}}$ from cell $i$ to downslope receiver $j$ as surface run-on, and add it to the liquid input pool before evaluating infiltration on cell $j$.
- **Rationale**:
  - In complex landscapes, runoff generated on upslope impervious surfaces, exposed bedrock, or saturated hillslopes frequently flows into downslope vegetative buffers, alluvial fans, or high-permeability soils.
  - Evaluating infiltration with run-on water included in the available surface pool captures run-on re-infiltration dynamics (critical for Green Infrastructure and land-cover change impact assessment) without requiring full 2D Saint-Venant hydrodynamic solvers.

---

## 23. In-Place Land Cover Parameter Modification (`apply_land_cover`)
- **Decision**: Provide `drip.apply_land_cover()` that updates physical parameters (`canopy_max_storage_mm`, `vic_b_infilt`, `scs_curve_number`, `impervious_fraction`, `overland_manning_n`, LAI, and albedo) across the raster in-place via `set_param_grid()` rather than rebuilding the `Model` instance.
- **Rationale**:
  - Land-use change studies frequently evaluate dozens of alternative urbanization, afforestation, or agricultural transition scenarios. Rebuilding the entire model re-allocates Rust memory, re-computes topological DAG level sets, and resets initial conditions.
  - Updating parameters in-place allows instantaneous scenario evaluations and resets with zero memory re-allocation overhead.

---

## 24. Deltares Wflow.jl SBM Preset & Modular Architecture
- **Decision**: Integrate the Wflow Land Hydrology SBM model as a canonical preset (`ModelPreset::WflowSbm` with alias `"wflow"`) and first-class modular options across individual physics stages (`CanopyOption::Gash`, `CanopyOption::ModifiedRutter`, `SnowOption::HbvSnow`, `InfiltrationOption::WflowSbm`, `PercolationOption::WflowSbm`, `BaseflowOption::WflowSbm`, `GroundwaterOption::WflowSbm`).
- **Rationale**:
  - *Unified Extensibility*: Rather than creating an isolated WFlow simulator, incorporating SBM components into `drip`'s standard 12-stage physics framework allows users to either run the pure Wflow.jl SBM configuration or mix-and-match WFlow components with other presets (e.g., Gash canopy with VIC infiltration, or SBM soil with Muskingum-Cunge routing).
  - *Standardized Preset Instantiation*: Setting canonical 4-layer soil thicknesses (`[0.05, 0.05, 0.30, 0.80]` m), literature parameter bounds, and kinematic wave overland/channel routing provides zero-boilerplate replication of Deltares Wflow.jl models.

---

## 25. Dedicated `wflow.rs` Physics Module with Stage Integration
- **Decision**: Encapsulate specialized mathematical routines (Gash analytical equations, sub-daily Modified Rutter, HBV-96 snowpack with refreezing, HBV-light glacier conversion/melt, Feddes reduction $\alpha(h)$, frozen soil reduction $f_{\text{frozen}}$, exponential $K_{\text{sat}}(z)$ profiles, Zammouri/Wang capillary rise, and water demand/irrigation) in `crates/drip-core/src/physics/wflow.rs`, called from the respective stage modules (`canopy.rs`, `snow.rs`, `et.rs`, etc.).
- **Rationale**:
  - *Cohesion & Testability*: Grouping the related WFlow physics in one module keeps the mathematical logic cohesive and allows focused unit testing of WFlow algorithms in isolation while maintaining strict compatibility with stage interfaces.
  - *Zero Bloat*: Reuses existing core structures (`HruParams`, `HruState`, `HruFluxes`, `AquiferParams`, `AquiferState`) without duplicating memory layouts or state machinery.

---

## 26. Physical Soil Moisture Accounting for Feddes Transpiration & Capillary Rise
- **Decision**: Extract plant transpiration directly from unsaturated soil moisture fractions $\theta_n$ weighted by root fractions and modulated by the Feddes reduction factor $\alpha(h)$, and replenish the bottom soil layer via capillary rise from `AquiferState.storage_mm`.
- **Rationale**:
  - In `drip`'s mass balance auditor, domain storage is computed from physical soil layers (`soil_moisture_fraction * thickness`) and aquifer storage (`AquiferState.storage_mm`).
  - Deducting transpiration directly from soil layer moisture ensures that every drop of evapotranspiration is accounted for in physical storage change ($\Delta S$), guaranteeing machine-precision mass conservation ($\epsilon < 10^{-10}\text{ mm}$) and preventing spurious balance errors during multi-day simulations.

---

## 27. Backward-Compatible Serde Defaults & `feddes_reduction_flag`
- **Decision**: Add all new WFlow parameters to `HruParams`, `HruState`, and `HruFluxes` using `#[serde(default)]` and gate Feddes reduction behind `feddes_reduction_flag: bool` (default `false`, set to `true` in `WflowSbm` preset).
- **Rationale**:
  - Existing model configurations and saved JSON/TOML files for VIC, HEC-HMS, WRF-Hydro, SWAT, TOPMODEL, and HBV remain 100% numerically identical and serialize/deserialize without schema errors.
  - Wflow SBM models activate Feddes root water uptake reduction and SBM water table dynamics explicitly without side effects on other model families.

---

## 28. Operator Splitting with Static Enum Dispatch over Dynamic Trait Objects (`Box<dyn Process>`)
- **Decision**: Represent selectable physics options for each process stage as enum variants implementing a common step signature rather than heap-allocated dynamic trait objects (`Box<dyn Process>`).
- **Rationale**:
  - Hydrological models evaluate thousands of HRUs across thousands of timesteps in their inner loops. Dynamic dispatch via trait objects causes vtable pointer chasing, prevents compiler inlining, and destroys CPU instruction cache prefetching and SIMD vectorization.
  - Static enum dispatch gives runtime configurability (via Python string or TOML) with the speed and zero-overhead memory layout of static Rust compilation.

---

## 29. Agnostic 1D HRU Array Coupled to Topologically Sorted Reach DAG with Kahn's Algorithm Level Sets
- **Decision**: Decouple land surface compute units (HRUs) from channel reaches using a 1D contiguous array and a sparse weight matrix, and schedule river reach routing using topological level sets derived via Kahn's algorithm (`crates/drip-core/src/network.rs`).
- **Rationale**:
  - Reaches at the same topological level (e.g. all headwater branches) have zero mutual dependencies and can execute in parallel via Rayon.
  - The level-set structure guarantees that upstream reach outflows are always fully computed before downstream reaches execute, preventing race conditions and eliminating artificial numerical lags.

---

## 30. Numerically Stable Softplus for Differentiable Surrogates ($\text{relu}(x) + \ln(1 + e^{-\beta|x|})/\beta$)
- **Decision**: Implement smooth softplus using `relu(x) + log1p(exp(-beta * abs(x))) / beta` instead of naive `(1 / beta) * ln(1 + exp(beta * x))` or clamped exponentials.
- **Rationale**:
  - Naive `exp(beta * x)` overflows float32 when $x > 88 / \beta$, and arbitrary clamping (e.g. `clamp(-50, 50)`) corrupts large capacity deficits (e.g., truncating a $160\text{ mm}$ soil deficit to $100\text{ mm}$ creates severe phantom runoff).
  - The relu + negative-exponential identity evaluates to $x$ when $x \gg 0$ and $0$ when $x \ll 0$, while $e^{-\beta |x|} \in (0, 1]$ never overflows for any $x \in (-\infty, \infty)$, providing finite, continuous autograd gradients everywhere.

---

## 31. Differentiable Continuous VIC Infiltration Curve over Fill-and-Spill Buckets
- **Decision**: In the differentiable tensor engine (`DiffDripModel`), evaluate surface runoff using the continuous VIC partial-area saturation curve $R_{\text{surf}} = P \cdot [1 - (1 - S/S_{\max})^b]$ rather than single fill-and-spill bucket thresholds.
- **Rationale**:
  - A single fill-and-spill bucket generates $0\text{ mm}$ of surface runoff until the entire soil deficit is filled $100\%$. In winter/spring conditions, this creates a multi-week dry sponge delay that completely erases early-season winter storm peaks.
  - The continuous partial-area saturation curve generates realistic immediate storm pulses from saturated sub-grid zones (riparian areas, thin soils) even when mean catchment moisture is at $30\text{--}40\%$, while remaining continuously differentiable with respect to $b$ and soil storage.

---

## 32. Bounded Neural Regionalization via Scaled Sigmoid Outputs
- **Decision**: Parameterize the output layer of the `ParameterNet` MLP with `sigmoid` scaled to physical parameter bounds: $P = Bounds_{\min} + (Bounds_{\max} - Bounds_{\min}) \odot \sigma(\text{MLP}(X))$.
- **Rationale**:
  - Unconstrained neural networks frequently output non-physical values (e.g., negative hydraulic conductivities, infiltration exponents $b < 0$, or porosity $< 0$) during early AdamW iterations, crashing the physics engine or creating numerical divergence.
  - Bounding the output space strictly enforces hydrological physical laws at the network output layer without requiring penalty loss terms.

---

## 33. Multi-Gauge Simultaneous Calibration Objective ($J = 0.5 \cdot KGE_{\text{headwater}} + 0.5 \cdot KGE_{\text{outlet}}$)
- **Decision**: Jointly calibrate against interior headwater gauges (e.g., Estill Fork 03574100) and downstream basin outlet gauges (e.g., Woodville 03574500) rather than outlet streamflow alone.
- **Rationale**:
  - Calibrating against outlet streamflow alone permits severe equifinality and compensating errors (tributaries can be wildly inaccurate as long as their downstream sum matches). Multi-gauge calibration constrains both upstream hillslope runoff generation and downstream channel routing/baseflow dynamics.

---

## 34. Exact NHDPlus Hydrography Ingestion via EPA/USGS REST APIs over Manual GIS Geometries
- **Decision**: Query the official EPA/USGS NHDPlus v2.1 MapServer REST API (`watersgeo.epa.gov`) directly in Python (`examples/extract_nhd_hydrography.py`) to retrieve official HUC-12 catchment boundary polygons, reach flowlines, measured channel lengths, and bed slopes as GeoJSON, rather than relying on manual schematic approximations.
- **Rationale**:
  - Delineating basins from raw elevation rasters requires downloading multi-gigabyte DEMs, pit filling, and manual pour point snapping.
  - The NHDPlus REST API returns the official federal hydrography geometries in seconds with zero GIS software dependencies, providing exact catchment areas ($994.4\text{ km}^2$) and channel slopes that improve Muskingum-Cunge routing correlation from $0.683$ to $0.741$.

---

## 35. Single Canonical User Surface & Retirement of `crates/drip-cli`
- **Decision**: Delete `crates/drip-cli` from the Cargo workspace and establish Python (`drip` + `drip-run`) as the single canonical user-facing contract. Expose `--schema` / `--help` CLI options and register `drip` as a direct console alias alongside `drip-run`.
- **Rationale**:
  - `crates/drip-cli` maintained an incompatible flat TOML parser, executed only a toy single-HRU loop, omitted presets like `wflow_sbm`, and duplicated `drip.schema()`. Consolidating around Python's declarative config runner avoids schema fragmentation while keeping execution powered by compiled Rust underneath.

---

## 36. Explicit Scoping of Differentiable Engine (`δ-drip`) as Bounded Surrogate
- **Decision**: Formally scope `crates/drip-core/src/diff/` as a bounded differentiable surrogate (`δ-drip`), fail fast (`Err` / `ValueError`) on unsupported configurations, enforce mass-conserving routing ($w_{\text{in}} + w_{\text{prev}} = 1.0$), wire all 8 parameter slots (`DIFF_PARAM_NAMES`), and spill storage overflow smoothly instead of truncating state tensors with `.clamp()`.
- **Rationale**:
  - Full analytical differentiability across all 12 stages, 4-layer soils, and D8 kinematic cascades in Candle would require thousands of lines of complex tensor logic. Scoping `δ-drip` as a clean, bounded surrogate prevents silent physical approximation bugs while delivering exact autograd gradients for neural parameter estimation.

---

## 37. Macro-Driven Parameter Registry over Struct Decomposition
- **Decision**: Keep `HruParams` flat, prune dead unread fields (`land_cover`, `soil_van_genuchten_alpha`, `root_dist_par`, `z_layered_m`, `open_water_fraction`, `surface_water_abstraction_fraction`) while retaining `elevation_m` metadata, and drive all scalar getters, setters, grid/array setters, `schema()`, and Python's `VALID_HRU_PARAMS` from declarative macros (`for_each_hru_f64_param!`). Expose `set_array_param` for vector parameters.
- **Rationale**:
  - Eliminates 5-way manual synchronization drift across `types.rs`, `schema.rs`, `crates/drip-py/src/lib.rs`, and `python/drip/__init__.py`. Fixes missing parameter bugs (such as `topmodel_m` crashing during calibration) permanently in a single compile-time source of truth.

---

## 38. Initial State Snapshot & Safe State Restoration on `reset()`
- **Decision**: Snapshot initial states (`initial_hrus_state`, `initial_aquifer_state`, `initial_reach_state`) in `DripModel` upon construction or when setting `initial_*` parameters, and restore the snapshot alongside `elapsed_seconds = 0.0` when calling `model.reset()`.
- **Rationale**:
  - Previously, `reset()` overwritten states with hardcoded 3-layer `Default::default()`, clobbering 4-layer soil columns (Wflow, Noah-MP, SWAT), destroying HEC-HMS zero antecedent storages, and leaking elapsed simulation time across calibration iterations.

---

## 39. Explicit Open-Boundary Water Accounting & Conservation Bug Fixes
- **Decision**: Maintain domain mass continuity against $\Delta S = (P + Q_{\text{in,ext}}) - (\text{ET} + Q_{\text{outlet}} + Q_{\text{diversion}} + Q_{\text{leakage}})$, add explicit open-boundary flux outputs, credit Wflow irrigation/return flow under `external_inflow_m3`, credit deep saturated leakage under `deep_leakage_m3`, and scale multi-edge lateral Darcy discharges proportionally before updating cell storage.
- **Rationale**:
  - Treating managed irrigation or deep leakage as closed internal processes breaks mass balance or requires hiding water in precipitation/outlet terms. Explicit accounting preserves strict mass balance auditing ($\epsilon < 10^{-4}\text{ m}^3$) while accurately reflecting managed hydrologic systems.

---

## 40. Outer-Loop Calibration Parallelism via `Model.clone()` and `ThreadPoolExecutor`
- **Decision**: Implement candidate evaluation concurrency at the DDS calibration level using `concurrent.futures.ThreadPoolExecutor(max_workers=workers)` with cloned `Model` instances, rather than adding intra-timestep `rayon` thread synchronization across HRU loops. Move `scipy` to optional `geo` dependencies.
- **Rationale**:
  - Because `Model.run()` releases Python's GIL, evaluating independent candidate parameter vectors across threads achieves linear CPU scaling across cores without thread locking overhead or complex level-set synchronization in Rust. Removing unused `rayon` streamlines binary size and compilation time.

---

## 41. Per-HRU `temp_offset_c` for Elevation Bands (Supersedes Decision 15)
- **Decision**: Add an explicit `temp_offset_c` field on `HruParams` and shift effective air temperature (`t_air`, `t_min`, `t_max`) at the start of each HRU step, replacing the earlier approach of shifting `snow_t_thresh_c` for elevation bands.
- **Rationale**:
  - Shifting `snow_t_thresh_c` only affected temperature-index snowmelt and broke for energy-balance snow, wet-bulb rain/snow partitioning, Penman-Monteith / Hargreaves ET, and soil temperature dynamics. Moreover, calibrating `snow_t_thresh_c` globally overwrote the per-band lapse offset. A dedicated `temp_offset_c` lapses temperatures uniformly across all physical stages and remains invariant under global parameter calibration.

---

## 42. Single-Source Preset Defaults (`DripModel::preset_defaults`) & Per-HRU Stage Overrides
- **Decision**: Centralize canonical preset soil layering and parameter defaults in `DripModel::preset_defaults()` and propagate optional `preset` names through `Model.from_preset`, `Model.distributed`, `Model.grid`, and `build_from_config`. Add `infiltration_override` and `transform_override` on `HruParams` so mixed catchments can specialize individual HRUs without duplicating model configurations.
- **Rationale**:
  - Previously, distributed, gridded, and TOML-built models initialized default 3-layer HRUs even when constructed from a 4-layer preset (`wflow_sbm`, `wrf_hydro`, `swat`), silently drifting from lumped preset behavior. Centralizing `preset_defaults()` guarantees consistent vertical discretization and literature defaults across every construction path.

---

## 43. Decoupled Stream-Aquifer Discharge Integrated Inside Reach Routing
- **Decision**: Have `step_stream_aquifer_exchange` update aquifer storage and head (`head_m`), enforce gaining-only discharge for `OneWayGaining`, and return net exchange discharge (`m³/s`) to be added to `net_inflow_m3_s` inside `step_reach_routing` rather than directly mutating `ReachState.storage_m3`.
- **Rationale**:
  - Mutating `ReachState.storage_m3` directly bypassed Muskingum and Muskingum-Cunge outflow equations (which route `inflow_m3_s` rather than `storage_m3`), trapping gaining groundwater permanently inside reach storage. Routing exchange as a lateral reach inflow ensures gaining and losing stream-aquifer fluxes appear accurately in downstream hydrographs while preserving strict mass balance.

---

## 44. Physically Bounded Non-Irrigation Abstraction & Continuous Nonlinear Physics
- **Decision**: Abstract Wflow non-irrigation water demand from connected aquifer storage (booking consumptive loss to `diversion_outflow_m3` and returning the remainder to reaches) instead of injecting external inflow; adopt continuous Todini ARNO baseflow with default `arno_d3 = 0.2`; implement implicit Newton-Raphson cumulative Green-Ampt with 24-hour dry inter-event resets; sub-step nonlinear Brooks-Corey / Van Genuchten percolation up to 1-hour steps; implement Dupuit-Boussinesq $T(h) = K_{\text{eff}} \bar{b}$ for `TopographicBoussinesq`; and solve `LevelPoolReservoir` via implicit backward-Euler bisection.
- **Rationale**:
  - Conjuring non-irrigation return flow as external water violated catchment water-balance semantics, `arno_d3 = 1.0` completely disabled the nonlinear `arno_d4` branch, explicit Green-Ampt/percolation/reservoir schemes lost accuracy or stability on daily timesteps, and cumulative event losses never reset between dry spells in multi-year runs.

---

## 45. Topological Outlet Summation & Dense Reach ID Remapping
- **Decision**: Compute basin outlet streamflow via `DripModel::outlet_streamflow_m3_s()` summing all topological outlets (`downstream[r].is_none()`) rather than reading the last reach index, and remap arbitrary or non-contiguous `reach_idx` values to dense `0..N` indices in `create_distributed_model`.
- **Rationale**:
  - Multi-outlet coastal domains and GIS-ordered reach tables do not guarantee that the basin outlet sits at index `N - 1` or that reach IDs are dense integers. Topological summation and deterministic ID remapping prevent silent misrouting and truncated outlet totals.

---

## 46. Fail-Closed Security & FFI Integrity Boundaries
- **Decision**: Enforce `allow_pickle=False` on NumPy grid loads, strict regex/range validation and `urlencode` on external REST connectors (USGS NWIS, Open-Meteo, EPA NHDPlus), workspace root confinement (`DRIP_MCP_ROOT`) and opt-in writes/network/resource caps in `drip-mcp`, key whitelisting on LLM-generated configs in `drip.ai.design_model`, `DripModel::validate_integrity()` on `set_state_json`, shape/finiteness/OOM checks across PyO3 entrypoints, and track `Cargo.lock` in git.
- **Rationale**:
  - Hydrological configs, `.npy` grids, JSON state snapshots, and MCP requests frequently originate from untrusted users or automated agents. Failing closed prevents arbitrary code execution via pickle, SSRF/path traversal/disk writes through MCP, ArcGIS SQL/URL injection, Rust FFI panics on malformed or strided NumPy buffers, and non-reproducible dependency resolution.

---

## 47. Multi-Level Parallelism: Scoped Intra-Model Rayon, Native `run_batch`, and Cluster Pickling (Extends Decision 40)
- **Decision**: Re-enable `rayon` directly inside `drip-core` and `drip-py` (already compiled in via `candle-core`) behind a cached per-thread-count pool manager (`parallel.rs`) with `ACTIVE_THREADS` scoping; parallelize HRU columns, D8 overland level sets, aquifer columns, lateral Darcy edges, and reach DAG level sets in 100% safe Rust using `disjoint_mut_refs()` and deterministic index-order reductions; expose native Rust `Model.run_batch()` and dynamic thread controls (`DRIP_NUM_THREADS`, `set_num_threads`, per-call `num_threads`); and implement validated Python `pickle` support on `Model` and `ModelConfig`.
- **Rationale**:
  - Outer-loop Python `ThreadPoolExecutor` alone (Decision 40) left single gridded/distributed simulations running on 1 CPU core, suffered Python GIL/marshaling overhead per batch member, lacked oversubscription guards when combining multi-worker jobs with multi-core models, and crashed when shipping `Model` objects across distributed cluster frameworks (`Dask`, `Ray`, `PySpark`, `multiprocessing` `spawn`).
  - Cached scoped Rayon pools allow dynamic per-call thread budgets without oversubscription; deterministic index-order reductions guarantee bit-for-bit equality between 1 and N threads; `StepScratch` reuse and zero-alloc `return_grids=False` eliminate per-step heap churn; and `pickle` support makes `drip` natively portable to multi-node clusters.

---

## 48. v1.0 Product Vision, Feature-Gated `diff`, API Freeze & Release Architecture
- **Decision**: Target v1.0 at applied hydrologists, geospatial/cloud scientists, and water resources engineers; feature-gate `candle-core`/`candle-nn` (`diff` optional feature); split `drip.calibration` and `drip.metrics` out of `drip.ai`; unify parameter mutation under `set_param(name, value, idx=None)`; return dict-compatible `SimulationResult`; add `schema_version = 1`; optimize single-node memory via `[f64; 12]` and inline 4-layer `SmallVec` + zero-copy forcing views; add sub-daily timestamps/diurnal physics, operational water management (boundary inflows, diversion schedules, rule-curve reservoirs), multi-gauge spatial calibration, optional `drip.geo` (`xarray`/chunked Zarr), and zero-MPI sub-basin DAG cluster partitioning; develop privately on `main` and publish once at `v1.0.0` to PyPI (Linux/macOS/Windows) and `crates.io` with `uv` as the standard package manager (no conda-forge).
- **Rationale**:
  - Aligns every engineering layer around real operational and cloud-scale hydrology workflows: lean default binary wheels (no mandatory ML framework weight), clean SemVer-ready API surface, zero-MPI continental scaling reusing the same reach boundary inflow ports needed for managed rivers, and tiered credibility combining exact analytical/HEC-HMS checks with diverse multi-climate USGS/SNOTEL benchmarks (followed post-1.0 by a full CAMELS study citing frozen `v1.0.0`).

---

## 49. Four-Tier Physics Verification Standard, FAO-56 Daily $e_s$, and Feddes $h_3$ Directionality
- **Decision**: Adopt an explicit four-tier verification standard exposed in `docs/verification/overview.md` (Tier 1 Analytical Identity, Tier 2 Strict Mass Conservation & Parallel/Cluster Invariance, Tier 3 Multi-Climate & Operational Regimes, Tier 4 Split-Sample Empirical Validation); use FAO-56 Eq. 12 mean saturation vapor pressure $e_s = (e^\circ(T_{\max}) + e^\circ(T_{\min})) / 2$ on daily Penman-Monteith steps (and Eq. 53 instantaneous $e^\circ(T)$ on sub-daily steps); enforce Feddes (1978) / `Wflow.jl` drought-stress directionality ($h_{3,\text{low}} = -800\text{ cm}$ at $T_p \le 1\text{ mm/d}$ interpolating to $h_{3,\text{high}} = -400\text{ cm}$ at $T_p \ge 5\text{ mm/d}$); and treat 1 km macroscale VIC grids as direct cell-to-reach runoff delivery (`flow_dir=None`) rather than cell-to-cell hillslope re-infiltration cascades.
- **Rationale**:
  - Mass conservation alone does not prove process equations yield correct flux magnitudes or timing. Writing closed-form textbook verification tests (`tests/test_physics_analytical.py`) directly surfaced and eliminated subtle deviations in FAO-56 daily VPD and inverted Feddes $h_3(T_p)$ endpoints.
  - Exposing both verified tolerances and remaining post-1.0 benchmarks (external `Wflow.jl` golden outputs and large-sample CAMELS) in user-facing documentation gives hydrologists transparent, reproducible evidence for model trust.

---

## 50. `Overbank-Labs/drip-hydrology` Naming Alignment & `v0.x` Pre-1.0 Release Strategy (Amends Decision 48)
- **Decision**: Rename the GitHub repository from `Overbank-Labs/drip-model` to **`Overbank-Labs/drip-hydrology`** for 1:1 alignment with the PyPI distribution `drip-hydrology` (retaining `import drip`, CLI `drip`, and `crates.io` `drip-core`), and publish initial releases under **`v0.x`** (`0.1.0`, `0.2.0`, ...) rather than jumping straight to `v1.0.0`.
- **Rationale**:
  - Bare `drip` is already taken on PyPI; aligning the GitHub repository name with `drip-hydrology` eliminates the repo/package naming discrepancy while keeping hydrology-specific discoverability (unlike generic `"model"`).
  - Staying in `v0.x` accurately communicates that the project is new and rapidly evolving, allowing ergonomic API iterations without violating the strict SemVer stability promise implied by `1.0.0`.

---

## 51. Custom Documentation Subdomain (`https://drip.overbanklabs.ai/`) on GitHub Pages
- **Decision**: Host the Material for MkDocs documentation site on GitHub Pages via GitHub Actions (`actions/deploy-pages@v4`) under the company custom subdomain **`https://drip.overbanklabs.ai/`**, auto-deploying on pushes to `main` affecting docs or Python docstrings, and pointing package metadata (`pyproject.toml`, `crates/drip-core/Cargo.toml`) to that domain.
- **Rationale**:
  - Reuses the existing GitHub Actions Pages pipeline with zero external hosting services, automatic Let's Encrypt TLS, and automatic redirection from `overbank-labs.github.io/drip-hydrology/`.
  - Per-project subdomains under `overbanklabs.ai` scale cleanly across future Overbank Labs repositories without requiring a shared reverse proxy or monorepo docs hub, while `drip.overbanklabs.ai` stays short and matches `import drip` / `drip` CLI.
  - Because `actions/deploy-pages` ignores repo `CNAME` files, the custom domain is configured in GitHub repository Pages settings, while `site_url` in `mkdocs.yml` ensures canonical URLs and `sitemap.xml` resolve to `https://drip.overbanklabs.ai/`.

---

## 52. Overbank Labs Visual Identity Alignment for MkDocs (`drip.overbanklabs.ai`)
- **Decision**: Align the Material for MkDocs theme (`mkdocs.yml`, `docs/stylesheets/extra.css`, `overrides/main.html`, `overrides/partials/footer.html`) with the Overbank Labs website design system (`overbank-style`): Deep Ocean Blue (`#05183a`) chrome/dark canvas, Vibrant Cyan (`#00c3da`) accents and primary buttons (with `#05183a` dark text for WCAG AAA contrast, never white text on cyan), AA-compliant `tide-600`/`tide-700` links on white (`tide-300` on dark navy), Space Grotesk display headings + Inter body + JetBrains Mono code, official brand PNG/OG assets, blue-to-cyan Mermaid diagram tokens (eliminating default purple), and `.bg-overbank` homepage hero with concentric contours and dual-layer wave divider.
- **Rationale**:
  - Creates seamless brand continuity between `https://overbanklabs.ai` and `https://drip.overbanklabs.ai` without abandoning MkDocs' fast static build, KaTeX math, `mkdocstrings`, or search.
  - Using CSS custom properties (`:root` + `[data-md-color-scheme]`), explicit `color-scheme`, `prefers-reduced-motion`, and `forced-colors` rules keeps the theme maintainable and accessible across light, dark, and high-contrast environments.

---

## 53. Rename Core Rust Crate `drip-core` → `drip-hydrology` for 1:1 Cross-Ecosystem Parity (Amends Decision 50)
- **Decision**: Rename the core Rust crate and workspace directory from `crates/drip-core` (`drip-core`) to **`crates/drip-hydrology` (`drip-hydrology`)**, publishing to `crates.io` as `drip-hydrology` (`use drip_hydrology::*;`) alongside PyPI `drip-hydrology` (`import drip`) and GitHub `Overbank-Labs/drip-hydrology`.
- **Rationale**:
  - Eliminates all cross-registry naming ambiguity prior to the first public `crates.io` release (where crate names are permanent once published): GitHub, PyPI, and `crates.io` all share the exact identifier `drip-hydrology`.
  - Since `drip-cli` was retired and `drip-py` is an internal PyO3 binding crate not published to `crates.io`, `drip-hydrology` is the sole public Rust library crate.

---

## 54. CI macOS Runner Pool Isolation, Release Multi-Python Matrix, and `requires-python <3.14` Guard
- **Decision**: Route routine macOS CI builds (`.github/workflows/ci.yml`) to `macos-15-intel`; migrate `.github/workflows/release.yml` off retired `macos-14` to native `macos-15` (`aarch64-apple-darwin`) and `macos-15-intel` (`x86_64-apple-darwin`) with explicit `actions/setup-python@v5` for Python `3.10`–`3.13` on macOS/Windows and explicit CPython `cp310`–`cp313` paths in `manylinux` Linux builds; and constrain `requires-python = ">=3.10,<3.14"` in `pyproject.toml`.
- **Rationale**:
  - GitHub-hosted `macos-latest` ARM64 pools hit repeated 15-minute runner acquisition timeouts (`The job was not acquired by Runner of type hosted even after multiple attempts`), causing 3 of 6 recent CI runs to fail with zero steps executed despite passing all Linux and Windows tests. Using `macos-15-intel` in routine CI uses the less congested Intel runner pool while `release.yml` continues shipping native Apple Silicon wheels on `macos-15`.
  - GitHub retired `macos-14` on November 2, 2026, which would fail `build-macos` immediately on release tagging; and without `actions/setup-python` on macOS/Windows, `--find-interpreter` only discovers one preinstalled Python rather than 3.10–3.13.
  - `crates/drip-py` pins `pyo3 = "0.23.5"`, whose maximum supported CPython minor version is `3.13`. Constraining `requires-python = ">=3.10,<3.14"` and pinning CPython `3.10`–`3.13` prevents `manylinux` wheel builds and user sdist installs on Python 3.14+ from failing with PyO3 version-ceiling errors until a follow-up upgrade to PyO3 ≥ 0.25.

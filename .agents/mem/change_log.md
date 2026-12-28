# Repository Change Log

All structural modifications, feature additions, and bug fixes must be recorded in this file.

---

## [Unreleased / Recent Updates]

### Release `v0.1.0` (PyPI & `crates.io`)
- Stamped `## [0.1.0] - 2026-12-28` in `CHANGELOG.md` and tagged `v0.1.0` on `Overbank-Labs/drip-hydrology` to publish `drip-hydrology 0.1.0` wheels/sdist to PyPI (Trusted Publishing) and `drip-hydrology 0.1.0` crate to `crates.io`.

### CI macOS Capacity Mitigation & Pre-Release Workflow Fixes
- `.github/workflows/ci.yml`: Switched macOS CI runner from `macos-latest` (saturated ARM64 pool causing 15-minute `not acquired by Runner of type hosted` timeouts on 3 of 6 recent runs, including run `52345052068`) to `macos-15-intel`.
- `.github/workflows/release.yml`:
  - Replaced retired `macos-14` runner (retired Nov 2, 2026) with `macos-15` (`aarch64-apple-darwin`) and `macos-15-intel` (`x86_64-apple-darwin`).
  - Added multi-version `actions/setup-python@v5` (`3.10`, `3.11`, `3.12`, `3.13`) to `build-macos` and `build-windows` (with `architecture: x64` on Windows) so `--find-interpreter` builds wheels for all supported CPython versions instead of only the single default runner Python.
  - Explicitly targeted `/opt/python/cp310-cp310`–`cp313-cp313` interpreters in `build-linux` to prevent `manylinux` containers from attempting incompatible Python 3.14+/PyPy builds against PyO3 0.23.
- `pyproject.toml`: Constrained `requires-python = ">=3.10,<3.14"` to match `pyo3 = "0.23"` support limits and package classifiers until a future PyO3 upgrade adds Python 3.14+ support.
- `Cargo.lock`: Updated yanked `serde`, `serde_core`, and `serde_derive` from `1.0.229` to `1.0.230` so `cargo package --locked` / `cargo publish --locked` runs with zero warnings.
- Recorded Decision 54 in `.agents/mem/decisions.md`.

### Rename Rust Core Crate (`drip-core` → `drip-hydrology`)
- Renamed `crates/drip-core/` to `crates/drip-hydrology/` and updated package name and `docs.rs` URL in `crates/drip-hydrology/Cargo.toml` (`drip-hydrology`), root `Cargo.toml`, `Cargo.lock`, `crates/drip-py/Cargo.toml`, `crates/drip-py/src/lib.rs`, and `crates/drip-hydrology/tests/basin_simulation.rs`.
- Updated CI/release workflows (`.github/workflows/ci.yml`, `.github/workflows/release.yml`), `CHANGELOG.md`, `README.md`, `docs/verification/overview.md`, `docs/guides/differentiable-neural.md`, and `AGENTS.md`.
- Recorded Decision 53 in `.agents/mem/decisions.md` and updated `.agents/mem/plan.md`.

### Apache 2.0 License Headers
- Added the `Copyright 2026 Overbank Labs LLC` Apache 2.0 license header to all 78 applicable comment-capable source, test, template, config, and workflow files (`*.py`, `*.rs`, `*.js`, `*.css`, `*.html`, `*.toml`, `*.yml`) using each format's native comment syntax (`#`, `//`, `/* */`, and Jinja `{#- -#}` for MkDocs templates).
- Preserved Python shebangs (`#!/usr/bin/env python3`) and Rust inner doc comments (`//!`). Left Markdown docs, lockfiles (`Cargo.lock`, `uv.lock`), JSON/GeoJSON data files, images, `LICENSE`, and `.gitignore` unchanged.

### Overbank Labs Brand Alignment & Docs UI Redesign
- Copied official Overbank Labs brand assets (`logo.png`, `favicon-32.png`, `apple-touch-icon.png`, `og-image.jpg`) into `docs/assets/brand/` and wired them in `mkdocs.yml` and `overrides/main.html`.
- Added Overbank Labs design token stylesheet (`docs/stylesheets/extra.css`) implementing the exact `river-*` (`#05183a`), `tide-*` (`#00c3da` / AA-compliant `#007e91` & `#5fd8e6`), `node-*`, `surface`, and `.bg-overbank` (`135deg`) palette across both light and dark (`slate` → Deep Ocean Blue) modes, Space Grotesk display + Inter body + JetBrains Mono typography, Overbank blue-to-cyan Mermaid diagram theming, WCAG AA/AAA button contrast, `68ch` prose measure, asymmetric heading rhythm, `tabular-nums` tables, dark-mode optical spacing, themed `::selection`/scrollbars, `@media (prefers-reduced-motion: reduce)`, and `@media (forced-colors: active)` support.
- Added MkDocs theme overrides (`overrides/main.html`, `overrides/partials/footer.html`) delivering a streamlined `.bg-overbank` homepage hero (concentric contours, dual-layer wave transition, sentence-case CTAs, install snippet—stripped of eyebrow pill and hero metric boxes) and Overbank Labs dark navy footer.
- Rewrote `docs/index.md` to eliminate low-level implementation jargon (e.g., zero-copy/GIL/Kahn phrasing), replaced boxed feature cards and duplicate CTA banner with a 2×2 navigation grid, borderless 2-column feature grid, blue-cyan Mermaid flowchart, and tabbed Python/CLI quickstart; updated `docs/js/katex.js` for Material `navigation.instant` (`document$.subscribe`) and added `overrides/**` to `.github/workflows/docs.yml`.
- Recorded Decision 52 in `.agents/mem/decisions.md`.

### Custom Docs Domain (`https://drip.overbanklabs.ai/`) & Auto-Deploy Workflow
- Set `site_url: https://drip.overbanklabs.ai/`, Overbank Labs copyright, and social links in `mkdocs.yml`.
- Updated `.github/workflows/docs.yml` to automatically deploy GitHub Pages on pushes to `main` touching `docs/**`, `mkdocs.yml`, `python/drip/**`, or `.github/workflows/docs.yml` (retaining manual `workflow_dispatch`).
- Updated `Homepage` and `Documentation` URLs in `pyproject.toml`, `homepage` in `crates/drip-core/Cargo.toml`, and added the hosted docs link to `README.md`.
- Recorded Decision 51 in `.agents/mem/decisions.md`.

### Repository Rename (`Overbank-Labs/drip-hydrology`) & `v0.x` Versioning Strategy
- Renamed GitHub repository from `Overbank-Labs/drip-model` to `Overbank-Labs/drip-hydrology` for 1:1 alignment with the `drip-hydrology` PyPI package (keeping `import drip`, `drip` CLI, and `drip-core` crate).
- Updated `origin` remote and all repository/documentation URLs across `crates/drip-core/Cargo.toml`, `crates/drip-py/Cargo.toml`, `pyproject.toml`, `mkdocs.yml`, `docs/getting-started.md`, `docs/guides/ai-and-mcp.md`, and `AGENTS.md`.
- Recorded Decision 50 in `.agents/mem/decisions.md` and updated `.agents/mem/plan.md` to ship initial public releases under `v0.x` before committing to `v1.0.0` SemVer stability.

### Overbank-Labs Org Transfer & Pre-v1.0 Packaging Polish
- Updated repository URLs, documentation author/repo links, and package metadata from `KMarkert/drip-model` to `Overbank-Labs/drip-model` across `mkdocs.yml`, `docs/getting-started.md`, `pyproject.toml` (`[project.urls]`), `crates/drip-core/Cargo.toml`, and `crates/drip-py/Cargo.toml`.
- Fixed `README.md` license footer (`MIT` → `Apache-2.0` matching `LICENSE` and manifests) and updated docs commands to `uv`.
- Removed unused `thiserror` dependency from `crates/drip-core/Cargo.toml`, switched `python/drip/mcp.py` `serverInfo.version` to `drip.__version__`, replaced retired `macos-13` runner in `.github/workflows/release.yml` with `macos-14` cross-compilation, added root `CHANGELOG.md`, and added manual `workflow_dispatch` GitHub Pages deploy workflow (`.github/workflows/docs.yml`).

### Cross-Platform CI Fixes (Linux, macOS, Windows)
- `.github/workflows/ci.yml`: Replaced bare `uv venv` (which failed when `astral-sh/setup-uv` pre-created `.venv`) with `uv venv --allow-existing --python ${{ matrix.python-version }}`; switched `maturin develop`, `pytest`, and `mkdocs` invocations to `uv run --no-sync` (preventing double-compilation and preventing `uv run pytest` from overwriting `--features diff` wheels); split multi-line commands into individual steps for strict cross-platform exit-code handling; and scoped MkDocs dependency installs to the Linux Python 3.11 docs job.
- `tests/test_config.py`: Formatted `tmp_path` output paths with `.as_posix()` inside TOML basic strings so Windows backslashes (`C:\Users\...`) do not trigger `tomllib.TOMLDecodeError: Invalid hex value`.

### Analytical Physics Verification, Empirical Benchmark Re-Validation & Verification Docs
- **Physics & API Fixes Surfaced by Analytical Audit**:
  - `crates/drip-core/src/physics/et.rs`: Updated daily `PenmanMonteith` saturation vapor pressure to exact FAO-56 Eq. 12 mean $e_s = (e^\circ(T_{\max}) + e^\circ(T_{\min})) / 2$ (preserving FAO-56 Eq. 53 instantaneous $e^\circ(T)$ on sub-daily steps).
  - `crates/drip-core/src/physics/wflow.rs` & `crates/drip-core/src/schema.rs`: Fixed inverted Feddes root-uptake $h_3(T_p)$ interpolation endpoints and schema descriptions so high evaporative demand ($T_p \ge 5\text{ mm/d}$) induces drought stress earlier ($h_{3,\text{high}} = -400\text{ cm}$) than low demand ($h_{3,\text{low}} = -800\text{ cm}$), matching Feddes (1978) and Deltares `Wflow.jl`.
  - `python/drip/__init__.py`: Auto-enabled 2D lateral groundwater connections in `create_grid_model()` whenever `config.lateral_gw != "isolated"`, and updated `create_distributed_model(..., params=...)` to forward array/vector parameters via `model.set_params()`.
- **Analytical Physics Verification Suite (`tests/test_physics_analytical.py`)**:
  - Added 11 analytical tests verifying FAO-56 Penman-Monteith (Examples 17 & 18), Hargreaves + 24-hour diurnal solar integral, Priestley-Taylor, Mein-Larson implicit Green-Ampt, VIC-3L Liang et al. (1994), SWAT CN moisture scaling, Noah-MP Schaake, HBV-$\beta$, TOPMODEL saturation & baseflow, Temp-Index & 2-Layer Energy Balance Snow + albedo decay, Brooks-Corey, Mualem–van Genuchten, SWAT storage percolation, ARNO two-regime baseflow, Dupuit-Forchheimer unconfined lateral Darcy, MODFLOW RIV gaining/losing conductance, Overland & Channel Kinematic Wave Manning equilibrium, Muskingum-Cunge (Cunge 1969), Broad-Crested Weir & Submerged Orifice Level-Pool Hydraulics, and Gash (1979) canopy interception.
- **Empirical Case Studies Re-Run & Updated**:
  - Re-ran `examples/verify_hms_replication.py` (peak `64.34` vs `64.37 m³/s`, $r = 0.999998$, NSE `0.999995`, KGE `0.999292`, mass error `1.87e-7 m³`).
  - Updated `examples/calibrate_utah_basin_vic_1km.py` (added true `timestamps`, geologically zoned `arno_d3` calibration over WY 2020–2022, withheld WY 2023–2024 flood validation, `--eval-only` flag, and polished scorecard layout) and `examples/verify_snotel_swe.py` (added `timestamps` and dynamic metrics), achieving out-of-sample composite validation KGE `0.553` (Upper Provo 5Y NSE `0.718` / $r=0.885$, American Fork 5Y NSE `0.758` / $r=0.924$) and 6-station independent SNOTEL SWE mean $r = 0.946$, mean NSE `0.702` (Trial Lake NSE `0.912`).
  - Regenerated and synced `docs/assets/hms_replication_comparison.png`, `docs/assets/utah_basin_vic_1km_results.png`, and `docs/assets/utah_snotel_swe_comparison.png`.
- **Verification Documentation Published**:
  - Created `docs/verification/overview.md` (4-tier Verification & Validation Matrix covering every physics option, execution equivalence guarantees, 6-regime suite, and throughput benchmarks) and `docs/examples/utah-basin-snotel.md`.
  - Updated `docs/examples/hec-hms-verification.md`, `docs/examples/paint-rock-basin.md`, `docs/index.md`, `README.md`, and `mkdocs.yml`.

### v1.0 Roadmap Implementation (Phases 1–5): Lean Packaging, Zero-Copy Performance, Operational Hydrology, Cloud Geo & Cluster Partitioning
- **Phase 1 — Foundation, API Ergonomics & Cross-Platform `uv` CI/Release**:
  - Feature-gated `candle-core`/`candle-nn` behind optional Cargo feature `diff` in `crates/drip-core` and `crates/drip-py`, cutting lean default release binary size to ~2.2 MB and exposing `drip.HAS_DIFF` (with clear `ImportError` stub for `NeuralTrainer` when omitted).
  - Added `SCHEMA_VERSION = 1` validation across `DripModel`, pickled `SerializablePyModel`, and TOML/JSON config ingestion.
  - Split deterministic `drip.metrics` (`calculate_signatures`, `diagnose`) and `drip.calibration` (`calibrate`) out of `drip.ai` (preserving backward-compatible re-exports).
  - Added dict-compatible `SimulationResult` (`python/drip/results.py`) supporting both attribute and key access across `step()`, `run()`, and `run_batch()`.
  - Unified `Model.set_param(name, value, idx=None)` across scalars, indexed params, 1D HRU arrays, 2D grids, and schema-disambiguated vector parameters.
  - Upgraded `.github/workflows/ci.yml` to `uv` across Linux/macOS/Windows (Python 3.10–3.13, testing both lean default and `--features diff` builds) and added `.github/workflows/release.yml` for cross-platform PyPI binary wheels + `crates.io` `drip-core` publishing.
- **Phase 2 — Single-Node Cache & Allocation Optimization**:
  - Replaced heap-allocated soil/percolation vectors with inline 4-layer `SoilVec` (`SmallVec<[f64; 4]>`) and replaced `monthly_lai`/`monthly_albedo` with inline `[f64; 12]`, eliminating 12+ heap allocations per HRU and per-step `percolation_mm` heap allocations.
  - Added zero-copy `ForcingView` trait (`drip-core`) and `NumpyForcingView` (`drip-py`), eliminating per-step `Vec<Forcing>` copies in `Model.run()` and `Model.run_batch()`.
  - Added reproducible scaling benchmark `benchmarks/bench_throughput.py`.
- **Phase 3 — Operational Hydrology Core**:
  - Added `day_of_year` and `hour_of_day` on `Forcing`, exact timestamp parsing (`python/drip/timestamps.py`), and sub-daily diurnal solar weighting in `physics/et.rs`.
  - Added reach water-management controls (`reach_inflows`, `reach_diversions`, `reservoir_releases`) on `ForcingView`, `step()`, `run()`, and `run_batch()`.
  - Upgraded `LevelPoolReservoir` (`physics/routing.rs`, `types.rs`, `schema.rs`, `engine.rs`) with 12-month target-storage guide curves (`reservoir_target_storage_m3`), `reservoir_min_release_m3_s`, `reservoir_max_release_m3_s`, prescribed release overrides, and optional direct lake surface precipitation/evaporation (`reservoir_direct_atmosphere`) under strict mass conservation.
  - Upgraded `drip.calibration.calibrate()` with multi-gauge weighted objectives (`{reach_idx: (obs, weight)}`), spatial `@zone` masks, and multiplicative `__scale` calibration.
- **Phase 4 — Cloud Geospatial I/O & Zero-MPI Cluster Partitioner**:
  - Added `python/drip/io.py` (centralized connectors & parsers) and `python/drip/geo.py` (`grid_model_from_xarray`, `run_xarray` with bit-identical chunked time streaming for large NetCDF/Zarr datasets, plus optional GeoTIFF/GeoParquet loaders).
  - Added `python/drip/cluster.py` (`partition_distributed_basin` & `DistributedBasinNetwork`) partitioning multi-reach river DAGs into independent sub-basin `Model` waves communicating via 1D boundary hydrographs across threads, `spawn` processes, Dask, or Ray.
- **Phase 5 — Multi-Climate Validation & Documentation**:
  - Added tests across `tests/test_v1_foundation.py`, `tests/test_v1_operational.py`, `tests/test_v1_geo_cluster.py`, and 6-regime `tests/test_v1_multiclimate_benchmarks.py`.
  - Updated `README.md` and MkDocs guides (`docs/guides/distributed-modeling.md`, `docs/guides/calibration-diagnostics.md`) for `uv` and v1.0 APIs.

### Multi-Core Intra-Model Parallelism, Native Batch Ensembles & Distributed Cluster Readiness
- **Configurable Rayon Thread-Pool Manager (`crates/drip-core/src/parallel.rs`)**:
  - Re-enabled `rayon = "1.12"` directly in `drip-core` and `drip-py` (already present in `Cargo.lock` via `candle-core`).
  - Added cached `rayon::ThreadPool` management honoring `DRIP_NUM_THREADS`, `RAYON_NUM_THREADS`, `std::thread::available_parallelism()`, process-wide `set_num_threads()` / `get_num_threads()`, and per-call `num_threads`.
  - Added panic-safe thread-local `ACTIVE_THREADS` scoping so `num_threads=1` runs purely on the calling thread without touching Rayon's global pool and nested calls never oversubscribe.
  - Added `disjoint_mut_refs()` in 100% safe Rust (`O(k)` via `split_at_mut`) for zero-unsafe parallel level-set mutation.
- **Intra-Model Multi-Core Physics & Allocation Elimination (`crates/drip-core/src/engine.rs`, `network.rs`, `physics/groundwater.rs`)**:
  - Added `overland_level_sets` via Kahn's algorithm in `ReachNetwork::with_overland_routing()` and strictly ascending sorted level sets for both overland and channel DAGs.
  - Parallelized independent HRU columns (`PAR_HRU_THRESHOLD = 128`), D8 overland topological wave levels, aquifer columns (`n_aq <= n_hru`), 2D lateral Darcy edge flux & state updates (`PAR_CONN_THRESHOLD = 256`), and river reach DAG level sets (`PAR_REACH_THRESHOLD = 32`) with deterministic index-order reductions (bit-for-bit identical between 1 and N threads).
  - Added `StepScratch` buffer reuse on `DripModel` (eliminating per-step heap allocations), skipped per-HRU output `Vec` allocations when `return_grids=False`, reused prior `final_storage_m3` across steps in `run_with_options_threaded`, and added `reset_from_template()`.
- **PyO3 Concurrency, Native `run_batch` & Cluster `pickle` Protocol (`crates/drip-py/src/lib.rs`, `python/drip/`)**:
  - Exposed `drip.set_num_threads()`, `drip.get_num_threads()`, `drip.available_threads()`, and per-call `num_threads` on `Model.run()`, `Model.step()`, `Model.run_batch()`, `drip.ai.calibrate()`, and declarative TOML/JSON `[simulation]`/`[calibration]` sections (capped in `drip-mcp`).
  - Released Python's GIL (`py.allow_threads`) inside `Model.step()`, `NeuralTrainer.predict_parameters()`, and parallel 3D grid buffer scattering inside `Model.run()`.
  - Added native Rust multi-core `Model.run_batch(param_sets, ...)` sharing zero-copy read-only forcing arrays across threads and automatically switching inner vs. outer parallelism to prevent oversubscription; wired `drip.ai.calibrate(..., workers>1)` to use `model.run_batch()`.
  - Implemented full `pickle` protocol (`module = "drip._drip"`, `__getnewargs__`, `__getstate__`, `__setstate__` with integrity validation) on both `ModelConfig` and `Model` (preserving grids, masks, level sets, and initial snapshots) for Dask, Ray, PySpark, SLURM, and `multiprocessing` (`spawn`) clusters.
- **Tests & Documentation**:
  - Added Rust tests (`test_disjoint_mut_refs_and_pool_budget`, `test_overland_level_sets`, `test_parallel_determinism_and_conservation`) and Python concurrency/cluster tests in `tests/test_multithreading.py` (64 Python tests + 35 Rust tests passing).
  - Updated `README.md`, `docs/index.md`, `docs/concepts/architecture.md`, and `docs/guides/calibration-diagnostics.md`.

### Full Review Audit Remediation: Physics Correctness, Preset Parity, FFI Safety & Security Hardening
- **Hydrology Physics & Mass Balance Fixes (`crates/drip-core/src/physics/`, `engine.rs`, `types.rs`, `schema.rs`)**:
  - *Canopy & Snow*: Used `params.canopy_gap_fraction` in `CanopyOption::Rutter` (`canopy.rs`). Fixed fresh-snow albedo initialization after bare ground, added bulk aerodynamic latent heat flux and physical sublimation, enforced cold-content energy deficit before melt onset, and warmed `snow_temp_c` on liquid water refreezing (`snow.rs`).
  - *ET & Root Extraction*: Added seasonal day-of-year $R_a$, elevation-adjusted psychrometric constant $\gamma(z)$, and FAO-56 Eq. 39 net outgoing longwave $R_{nl}$ (`et.rs`). Fixed `partition_aet` to accept `dt_seconds`, eliminate double `f_veg` scaling and compound loop decay, normalize `root_fractions`, and pass true `mm/day` potential transpiration into Feddes $\alpha(h)$.
  - *Infiltration & Inter-Event Reset*: Added `dry_seconds` and `green_ampt_cum_infil_mm` to `HruState` with 24-hour dry inter-event reset for `event_precip_mm`, `initial_loss_satisfied_mm`, and `green_ampt_cum_infil_mm`. Applied `impervious_fraction` before `WflowSbm`; fixed VIC `w_max = total_porosity_mm` (removing double $(1+b)$); implemented implicit Newton-Raphson cumulative `GreenAmpt`; normalized `HbvBeta` by field capacity; added CN1/CN3 moisture scaling to `SwatCurveNumber`; replaced hardcoded `0.1` floor in `Richards1DFiniteVol` with Brooks-Corey Darcy-Buckingham surface flux (`infiltration.rs`).
  - *Percolation & Baseflow*: Sub-stepped nonlinear `BrooksCorey`, `VanGenuchten`, and `WflowSbm` percolation (up to 1-hour sub-steps) and switched `LinearBucket` to exponential recession (`percolation.rs`, `wflow.rs`). Fixed Todini ARNO continuous nonlinear baseflow equation and updated default `arno_d3` from `1.0` to `0.2` (`baseflow.rs`, `types.rs`, `schema.rs`). Divided `BaseflowOption::WflowSbm` and Topog_SBM lateral drainage by `flow_length_m` and prevented double baseflow when both `BaseflowOption::WflowSbm` and `GroundwaterOption::WflowSbm` are active (`baseflow.rs`, `wflow.rs`, `engine.rs`).
  - *Groundwater, Stream-Aquifer & Wflow Water Demand*: Fixed capillary rise volume conservation when aquifer and HRU areas differ (`groundwater.rs`, `wflow.rs`). Made `KarstDualPorosity` matrix-conduit exchange bidirectional and synced `head_m`; implemented Dupuit-Boussinesq head-dependent transmissivity $T(h) = K_{\text{eff}} \bar{b}$ for `TopographicBoussinesq`; restricted `OneWayGaining` to gaining exchange only, used trapezoidal stream depth, updated aquifer `head_m`, and routed stream-aquifer discharge through `step_reach_routing` (`groundwater.rs`, `routing.rs`). Abstracted Wflow non-irrigation demand from connected aquifer storage rather than conjuring external inflow, booking consumptive loss to `diversion_outflow_m3` (`wflow.rs`, `engine.rs`). Fixed `n_aq != n_hru` reach baseflow lookup and synced `head_m` when setting `initial_gw_storage_mm` (`engine.rs`).
  - *Routing & Outlets*: Added trapezoidal `side_slope` geometry to `MuskingumCunge` and `KinematicWave`, dynamically sized `inflow_history_m3_s` (up to `2048`) for long lag times, replaced explicit `LevelPoolReservoir` with an unconditionally stable implicit backward-Euler bisection solver (`routing.rs`), and added `outlet_streamflow_m3_s()` summing all topological outlets (`downstream[r].is_none()`) instead of assuming the last reach index (`engine.rs`).
  - *Elevation Lapsing & Per-HRU Overrides*: Added `temp_offset_c`, `infiltration_override`, and `transform_override` to `HruParams` (`types.rs`, `schema.rs`, `engine.rs`), replacing `snow_t_thresh_c` shifting for elevation bands in `python/drip/__init__.py`.
- **Differentiable Engine (`crates/drip-core/src/diff/`)**:
  - Moved rain/snow partitioning before canopy interception and averaged `p_routing_k` across multi-HRU reaches (with basin mean fallback for confluence reaches) (`diff/engine.rs`).
  - Masked non-finite (`NaN`) observations in `differentiable_kge_loss` and validated gauge slice lengths and reach bounds in `train_multi_gauge` (`diff/trainer.rs`).
- **Preset Parity, PyO3 FFI Hardening & Python Layer (`crates/drip-py/src/lib.rs`, `python/drip/`)**:
  - Added `DripModel::preset_defaults()` and propagated `preset` through `Model.from_preset`, `Model.distributed`, `Model.grid`, `create_distributed_model`, `create_grid_model`, and `build_from_config`.
  - Validated `dt_seconds > 0`, forcing array shapes, `MAX_GRID_CELLS` OOM bounds, and `NeuralTrainer.train` inputs before releasing the GIL; supported non-contiguous NumPy arrays via `Cow` fallbacks without FFI panics; unified `temp_min`/`temp_max` defaults ($\pm 5^\circ\text{C}$) across `step()` and `run()`; fixed spatial `step()` to forward all auxiliary forcings; generated complete `get_params()` via schema macros; mapped out-of-bounds indices to `IndexError` and non-finite inputs to `ValueError`; validated `set_state_json` with `DripModel::validate_integrity()`.
  - Remapped non-contiguous/out-of-order reach IDs in `create_distributed_model`, inspected CF `units` attributes before scaling NetCDF forcing units in `config.py`, and wrapped `ThreadPoolExecutor` in a `with` context manager in `ai.py`.
- **Security Hardening (`python/drip/config.py`, `mcp.py`, `ai.py`, `.gitignore`)**:
  - Disabled pickle deserialization (`allow_pickle=False`) on `.npy` grid loading.
  - Added regex/range validation and `urllib.parse.urlencode` query encoding to USGS NWIS, Open-Meteo, and EPA NHDPlus connectors, preventing SQL/URL injection.
  - Confined `drip-mcp` file paths to `DRIP_MCP_ROOT` (defaulting to CWD), gated file writes (`DRIP_MCP_ALLOW_WRITES=1`) and network calls (`DRIP_MCP_ALLOW_NETWORK=1`), bounded stdin lines (10 MB), and capped MCP grid size, `max_evals`, and `workers`.
  - Separated system/user prompts and whitelisted `ModelConfig` keys in `drip.ai.design_model`.
  - Stopped ignoring `Cargo.lock` in `.gitignore` for reproducible Rust dependency builds.
- **Tests & Documentation**:
  - Added 4 Rust unit tests in `crates/drip-core/src/engine.rs`, updated `crates/drip-core/tests/basin_simulation.rs` for per-HRU overrides, and added 9 Python regression tests in `tests/test_review_fixes.py` (32 Rust tests + 58 Python tests passing).
  - Updated `README.md` and `docs/` (`index.md`, `physics/overview.md`, `physics/atmospheric-canopy-snow.md`, `physics/infiltration-transform.md`, `physics/subsurface-groundwater.md`, `reference/parameter-catalog.md`) to match implemented physics and parameter units (`mkdocs build --strict` passing).

### Stabilization, Architecture Parity & Single-Surface Consolidation
- **Consolidated Single Canonical CLI & Python Surface**:
  - Deleted `crates/drip-cli` from Cargo workspace.
  - Added `--schema` (`-s`) and `--help` (`-h`) CLI flags to `drip-run` (`python/drip/config.py`).
  - Registered `drip = "drip.config:main"` console script in `pyproject.toml` as an alias alongside `drip-run`.
  - Moved `scipy>=1.10` from core `dependencies` to `[project.optional-dependencies] geo`.
  - Added helpful error hints when running configs with gitignored datasets (e.g. `examples/utah_basin_vic_1km.toml`).
- **Unified Macro-Driven Parameter Registry**:
  - Implemented `for_each_hru_f64_param!`, `for_each_hru_bool_param!`, `for_each_hru_vec_param!`, `for_each_aquifer_param!`, `for_each_reach_f64_param!`, and `for_each_reach_vec_param!` in `crates/drip-core/src/schema.rs`.
  - Generated `set_scalar_param`, `get_scalar_param`, and `set_vec_param` methods on `HruParams`, `AquiferParams`, and `ReachParams`, eliminating manual match synchronization.
  - Pruned 6 dead unread fields (`land_cover`, `soil_van_genuchten_alpha`, `root_dist_par`, `z_layered_m`, `open_water_fraction`, `surface_water_abstraction_fraction`) and removed uncalled `wet_roots_fraction`.
  - Retained `elevation_m` metadata on `HruParams`.
  - Exposed `set_array_param` on `Model` for multi-layer soils, root fractions, and reservoir tables.
  - Exposed `valid_hru_params()` in PyO3 (`_drip`), dynamically populating `python/drip.VALID_HRU_PARAMS`.
  - Fixed `topmodel` calibration KeyError by adding `topmodel_m`, `topmodel_ln_te`, and `topmodel_ti_mean` to parameter registry and preset catalog.
- **Initial State Snapshots & Reset Fix**:
  - Added `initial_hrus_state`, `initial_aquifer_state`, and `initial_reach_state` fields to `DripModel`.
  - Updated `reset()` to restore the initial state snapshot and reset `elapsed_seconds = 0.0`, preserving custom 4-layer soil profiles and zero antecedent conditions across calibration iterations.
- **Bounded Differentiable Surrogate Engine (`δ-drip`)**:
  - Added strict validation `DiffDripModel::validate_config`, failing fast on unsupported active process stages.
  - Removed arbitrary `* 0.98` / `* 0.99` reach loss multipliers, enforcing mass-conserving reach routing: $Q_{\text{out}} = w_{\text{in}} I_t + (1 - w_{\text{in}}) Q_{t-1}$.
  - Wired `reach_lengths_m` and `reach_slopes` tensors into dynamic reach routing weighting.
  - Wired all 8 parameter columns cleanly: `canopy_max_storage_mm`, `infil_param`, `perc_rate`, `baseflow_rate`, `gw_k_matrix`, `gw_k_conduit`, `karst_exchange_k`, `routing_k`.
  - Replaced upper `.clamp()` storage truncations with smooth overflow spills.
  - Exposed `DIFF_PARAM_NAMES` and `trainer.parameter_names`.
- **Open-Boundary Mass Accounting & Conservation Fixes**:
  - Expanded `MassBalanceReport`, `StepOutput`, and `SimulationOutput` with `external_inflow_m3`, `diversion_outflow_m3`, and `deep_leakage_m3` fields while preserving `mass_balance_error_m3` and `cumulative_balance_error_m3`.
  - Fixed Wflow paddy irrigation: deducted paddy ET from `paddy_depth_mm`, accounted for it under domain ET, and resolved `(1 + eff)` double-injection into ponding and infiltration.
  - Booked Wflow irrigation and return flows to `external_inflow_m3`, and SBM `max_leakage_mm_d` to `deep_leakage_m3`.
  - Fixed multi-edge lateral Darcy flow limiter: scaled outgoing fluxes proportionally by donor capacity before updating cell storage.
  - Validated that `hru_to_reach` weights sum to 1.0 per HRU.
- **Multi-Worker Parallel Calibration & Zero-Copy Improvements**:
  - Removed unused `rayon` dependency from `drip-core` Cargo.toml.
  - Read strided NumPy forcing arrays directly per step in PyO3 inside `py.allow_threads` without allocating full `Vec<Vec<Forcing>>` upfront.
  - Plumbed `return_grids` into `DripModel::run_with_options` to skip allocating and cloning 7 HRU spatial vectors when `return_grids=False`.
  - Added `Model.clone()` method in PyO3.
  - Forwarded `vapor_press`, `wind_speed`, `pet`, and `months` in `drip.ai.calibrate` and `drip.config.run_from_config`.
  - Added `workers: int = 1` parallel multi-candidate evaluation in `drip.ai.calibrate` using `ThreadPoolExecutor`.
- **MCP Server & AI Improvements**:
  - Upgraded `python/drip/mcp.py` to support `drip_run_workflow` executing full declarative workflows directly.
  - Enhanced `drip.ai.design_model` with `transform` and `wflow_sbm` awareness.
- **Hygiene & CI**:
  - Deleted stray screenshot in `examples/`.
  - Consolidated canonical documentation figures into `docs/assets/` and gitignored generated `examples/*.png`.
  - Added `.github/workflows/ci.yml` running Rust tests, maturin develop, pytest, and `mkdocs build --strict`.

### Deltares Wflow.jl Land Hydrology SBM Suite & Preset (`wflow_sbm` / `wflow`)
- **Added Dedicated Wflow SBM Physics Module (`crates/drip-core/src/physics/wflow.rs`)**:
  - Implemented `step_gash_canopy`: Gash (1979) analytical interception with saturation threshold $P' = -\frac{\bar{R} S}{\bar{E}_w} \ln[1 - \frac{\bar{E}_w}{\bar{R}} (1 - p - p_t)^{-1}]$, wetting-up phase, wet canopy evaporation, throughfall, and LAI climatology ($S_{\text{leaf,max}} = S_{\text{leaf}} \cdot \text{LAI}$, $S_{\text{canopy,max}} = S_{\text{leaf,max}} + S_{\text{wood,max}}$, $p = \exp(-k \cdot \text{LAI})$). Strict mass conservation.
  - Implemented `step_modified_rutter_canopy`: sub-daily simplified Rutter without drainage, fixed stemflow fraction ($0.1 \times f_{\text{canopygap}}$), direct throughfall, and canopy capacity overflow. Strict mass conservation.
  - Implemented `step_hbv_snow_and_glacier`: HBV-96 snow routine with dry snow (`swe_mm`) and liquid pore water (`snow_liquid_mm`), degree-day melt, refreezing ($s_{\text{refreeze}} = 0.05$), liquid water holding capacity ($s_{\text{whc}} = 0.10$), and snow runoff.
  - Implemented HBV-light glacier module: cell glacier fraction ($f_{\text{glacier}}$), glacier ice storage (`glacier_store_mm`), snow-to-ice conversion ($g_{\text{snow to ice}}$), and degree-day glacier melt ($g_{\text{ddf}}$) when snowpack on glacier $< 10$ mm.
  - Implemented Feddes root water uptake reduction: `feddes_water_uptake_reduction` evaluating $\alpha(h)$ across pressure heads $h_1$ (anoxia), $h_2$ (field capacity), $h_3(T_p)$ (critical drought stress dynamically interpolated with potential transpiration between 1 and 5 mm/d), and $h_4$ (wilting point).
  - Implemented Brooks-Corey suction head: `brooks_corey_pressure_head` from volumetric moisture $\theta$.
  - Implemented `wet_roots_fraction`: sigmoid function with `root_dist_par` based on water table depth and rooting depth.
  - Implemented `step_wflow_infiltration`: partitioned compacted / non-compacted infiltration, near-surface soil temperature dynamics ($T_{\text{soil}}^t = T_{\text{soil}}^{t-1} + w_{\text{soil}}(T_{\text{air}} - T_{\text{soil}}^{t-1})$), frozen soil infiltration reduction factor ($f_{\text{frozen}}$), Hortonian infiltration excess, and saturation excess overland flow.
  - Implemented `step_wflow_percolation`: multi-layer Brooks-Corey unsaturated transfer ($c_n = (2 + 3\lambda)/\lambda$), exponential and exponential-constant $K_{\text{sat}}(z)$ depth profiles, and unsaturated to saturated store drainage ($Q_{\text{transfer,pot}} = K_{v0} \Delta t \exp(-f_{Kv} z_{\text{watertable}}) \frac{S_{\text{unsat}}}{S_{\text{deficit}}}$).
  - Implemented `step_wflow_groundwater`: SBM saturated store tracking with water table depth, Zammouri/Wang capillary rise ($C_{\text{act}} = C_{\text{max}} (1 - z_{\text{watertable}} / z_{\text{cap,maxdepth}})^{n_{\text{cap}}}$), saturated zone leakage ($L_{\text{max}}$), and Topog_SBM lateral kinematic wave baseflow.
  - Implemented `step_water_demand_and_irrigation`: non-irrigation gross/net demand with return flow ($f_{\text{return}} = 1 - d_{\text{net}} / d_{\text{gross}}$), non-paddy irrigation (depletion below $h_3$), and paddy ponding irrigation ($h_{\text{min}}, h_{\text{opt}}, h_{\text{max}}$).
- **Core Configuration & Type Extensions (`crates/drip-core`)**:
  - `crates/drip-core/src/config.rs`: Added `CanopyOption::Gash`, `CanopyOption::ModifiedRutter`, `SnowOption::HbvSnow`, `InfiltrationOption::WflowSbm`, `PercolationOption::WflowSbm`, `BaseflowOption::WflowSbm`, `GroundwaterOption::WflowSbm`, and `ModelPreset::WflowSbm`. Configured standardized preset in `ModelConfig::from_preset(ModelPreset::WflowSbm)`.
  - `crates/drip-core/src/types.rs`: Added Wflow parameters to `HruParams` with serde defaults (`gash_r_bar_mm_h`, `gash_evap_wet_mm_h`, `canopy_gap_fraction`, `stemflow_fraction`, `specific_leaf_storage_mm`, `storage_wood_mm`, `canopy_k_extinction`, `snow_refreeze_factor`, `snow_whc`, `glacier_fraction`, `glacier_melt_factor_mm_c_d`, `glacier_melt_t_thresh_c`, `glacier_snow_to_ice_rate`, `feddes_h1_cm` .. `feddes_h4_cm`, `feddes_alpha_h1`, `root_dist_par`, `air_entry_pressure_head_cm`, `f_kv_decay_m`, `z_exp_m`, `z_layered_m`, `compacted_fraction`, `compacted_infil_factor`, `w_soil`, `f_red_frozen`, `soil_infiltration_reduction_flag`, `feddes_reduction_flag`, `capillary_max_depth_m`, `capillary_n`, `max_leakage_mm_d`, `open_water_fraction`, `non_irrigation_gross_demand_mm_d`, `non_irrigation_net_demand_mm_d`, `irrigation_trigger`, `irrigation_efficiency`, `irrigation_max_rate_mm_d`, `paddy_h_min_mm`, `paddy_h_opt_mm`, `paddy_h_max_mm`, `surface_water_abstraction_fraction`). Added state fields to `HruState` (`glacier_store_mm`, `soil_temp_c`, `paddy_depth_mm`, `water_table_depth_m`, `sbm_saturated_store_mm`) and flux fields to `HruFluxes` (`glacier_melt_mm`, `leakage_mm`, `irrigation_applied_mm`, `return_flow_mm`).
  - `crates/drip-core/src/physics/canopy.rs`: Integrated `step_gash_canopy` and `step_modified_rutter_canopy`.
  - `crates/drip-core/src/physics/snow.rs`: Integrated `step_hbv_snow_and_glacier`.
  - `crates/drip-core/src/physics/et.rs`: Integrated Feddes root water uptake reduction and Brooks-Corey suction head with `feddes_reduction_flag`.
  - `crates/drip-core/src/physics/infiltration.rs`: Integrated `step_wflow_infiltration`.
  - `crates/drip-core/src/physics/percolation.rs`: Integrated `step_wflow_percolation`.
  - `crates/drip-core/src/physics/baseflow.rs`: Integrated Topog_SBM lateral kinematic wave baseflow.
  - `crates/drip-core/src/physics/groundwater.rs`: Integrated `step_wflow_groundwater`.
  - `crates/drip-core/src/diff/engine.rs`: Added match arms for all new Wflow options in differentiable Candle tensor pipeline.
  - `crates/drip-core/src/engine.rs`: Configured `DripModel::from_preset(ModelPreset::WflowSbm)` with standard 4-layer profile (`[0.05, 0.05, 0.30, 0.80]` m). Added near-surface soil temperature dynamics and irrigation water accounting during stepping. Included glacier ice and paddy ponding storage in domain mass balance auditing.
  - `crates/drip-core/src/schema.rs`: Registered `wflow_sbm` preset metadata and updated stage options list.
- **Python Bindings & High-Level API (`crates/drip-py`, `python/drip`)**:
  - `crates/drip-py/src/lib.rs`: Added string parsers for `"gash"`, `"modified_rutter"`, `"hbv_snow"`, `"wflow_sbm"` (and aliases `"wflow"`, `"sbm"`). Exposed Wflow parameters in `set_param`, `set_param_grid`, `set_param_array`, and `get_hru_param`.
  - `python/drip/__init__.py`: Registered `"wflow_sbm"` and `"wflow"` in `drip.presets()` with standard literature calibration bounds.
  - `tests/test_model_presets.py`: Added `test_wflow_sbm_full_hydrology` and updated `test_presets_catalog` and `test_preset_lumped_simulation`.
  - `docs/concepts/presets.md`: Documented Section 7 Deltares Wflow.jl SBM preset, physics configurations, and calibration bounds.

### 2D Raster Grid Modeling, Native `[T, y, x]` I/O & Kinematic Wave Overland Flow
- **Added Kinematic Wave Overland Sheet Flow (`TransformOption::KinematicWave`)**:
  - `crates/drip-core/src/config.rs`: Added `TransformOption::KinematicWave`.
  - `crates/drip-core/src/types.rs`: Added `overland_manning_n: f64` (default $0.15$), `slope: f64` (default $0.01$), and `flow_length_m: f64` (default $1000.0$) to `HruParams` with serde defaults. Added `overland_flow_mm: f64` and `runon_mm: f64` to `HruFluxes`.
  - `crates/drip-core/src/physics/transform.rs`: Implemented implicit backward-Euler Manning overland sheet flow solved via Newton-Raphson:
    $$h + \left(\frac{\Delta t \sqrt{S_0}}{100 L n_{\text{ov}}}\right) h^{5/3} = h_{\text{avail}}$$
    Yields unconditionally stable overland routing for arbitrary cell dimensions ($\Delta x \sim 10\text{--}1000\text{ m}$) and large timesteps ($\Delta t = 1\text{ h -- }24\text{ h}$) with strict machine-precision mass conservation.
- **Added Cell-to-Cell Overland Routing & Run-On Re-Infiltration**:
  - `crates/drip-core/src/network.rs`: Added `overland_downstream: Option<Vec<Option<usize>>>` and `overland_topo_order: Option<Vec<usize>>` to `ReachNetwork`. Added `with_overland_routing()` builder that validates the overland DAG for cycles via Kahn's algorithm.
  - `crates/drip-core/src/network.rs`: Fixed `ReachNetwork::single_reach(num_hrus)` weight assignment to `1.0` (was previously divided by $N$, which undercounted lateral inflow for multi-HRU single reach models).
  - `crates/drip-core/src/engine.rs`: Ordered HRU stepping by `overland_topo_order`. Routed overland outflow from cell $i$ to downslope receiving cell $j$ as surface run-on $q_{\text{runon}}$, allowing upslope overland flow to re-infiltrate in downslope vegetative/pervious cells before entering stream reaches.
  - `crates/drip-core/src/engine.rs`: Ensured only terminal overland cells (or stream channel cells) discharge overland runoff into reach lateral inflow. Routed aquifer baseflow to the specific reach mapped to that HRU cell.
  - `crates/drip-core/src/physics/groundwater.rs`: Updated lateral Darcy flux limiter to scale by each cell's actual area (`aquifer_params[i].area_m2`) rather than hardcoded 1 km².
- **Added Spatial Field Collection to Model Outputs**:
  - `crates/drip-core/src/engine.rs`: Added per-HRU spatial fields to `StepOutput` and `SimulationOutput`: `hru_et_mm`, `hru_surface_runoff_mm`, `hru_overland_flow_mm`, `hru_overland_storage_mm`, `hru_swe_mm`, `hru_soil_moisture` (depth-weighted root-zone fraction), and `hru_recharge_mm`.
- **Added Native `[T, y, x]` Interface & Parameter Grid Setters in PyO3 (`crates/drip-py/src/lib.rs`)**:
  - Added `grid_shape`, `active_mask`, and `active_indices` getters on `PyModel`.
  - Added `Model.grid(...)` static constructor building 2D grid models directly from shape, cell resolution, active mask, 2D DEM, slopes, D8 flow directions, and optional 2D Darcy groundwater links.
  - Extended `Model.step()` to accept scalar or 2D `[ny, nx]` arrays and return 2D `[ny, nx]` NumPy arrays for all state/flux fields when `grid_shape` is set.
  - Extended `Model.run()` to accept 1D `[T]`, 2D `[T, N_hru]`, or 3D `[T, ny, nx]` NumPy arrays for meteorological forcings (`precip_mm`, `temp_c`, etc.) without requiring user-side flattening.
  - Formatted `Model.run()` outputs as 3D NumPy arrays `[T, ny, nx]` with `np.nan` for inactive cells outside the watershed mask.
  - Added `Model.set_param_grid(name, array_2d)` and `Model.set_param_array(name, array_1d)` for bulk spatial parameter updates.
- **Added High-Level Python Grid Functions (`python/drip/__init__.py`)**:
  - Implemented `drip.create_grid_model(shape, dx_m, dy_m, ...)`: high-level factory automating DEM slope derivation, D8 overland topology, 2D Darcy links, and canonical land-cover profile initialization.
  - Implemented `drip.apply_land_cover(model, land_cover_grid, ...)`: updates physical parameters (`canopy_max_storage_mm`, `vic_b_infilt`, `scs_curve_number`, `impervious_fraction`, `overland_manning_n`, LAI, albedo) across the raster in-place to evaluate land-cover transitions.
  - Added `overland_manning_n` defaults to all canonical profiles in `land_cover_profiles()` (`forest`: 0.35, `wetland`: 0.25, `grassland`: 0.15, `cropland`: 0.08, `bare_soil`: 0.05, `urban`: 0.015).
  - Added parameters to `VALID_HRU_PARAMS`.
- **Added Declarative TOML Grid Support (`python/drip/config.py`)**:
  - Supported `[domain] type = "grid"` with `shape = [ny, nx]`, `dx_m`, `dy_m`, and raster file inputs (`.npy`, `.csv`).
  - Preserved 3D spatial dimensions for NetCDF forcing ingestion when modeling gridded domains.
- **Added Tests & Documentation**:
  - `tests/test_grid_model.py`: Added 7 unit and integration tests verifying 3D I/O, masking, D8 overland cascade, land-cover change, 2D step, and declarative TOML config. All 42 tests passing.
  - Documented `create_grid_model` and `apply_land_cover` in `docs/reference/python-api.md`.
  - Added Section 6 "2D Raster Grid Modeling & Land-Cover Change" to `docs/guides/distributed-modeling.md`.
  - Documented `kinematic_wave` formulation and equations in `docs/physics/infiltration-transform.md`.
  - Added overland routing parameters to `docs/reference/parameter-catalog.md` and gridded domain schema to `docs/guides/declarative-config.md`.

### Comprehensive Material for MkDocs Documentation Suite
- **Added MkDocs Configuration & Infrastructure**:
  - Added root `mkdocs.yml` configured with Material theme (dark/light palette toggle, navigation tabs, sticky TOC, search).
  - Integrated `pymdownx.arithmatex` with client-side KaTeX rendering (`docs/js/katex.js` and CDN CSS/JS) for mathematical equations.
  - Integrated `pymdownx.superfences` custom fences for native client-side Mermaid.js diagram and flowchart rendering.
  - Integrated `mkdocstrings[python]` for Python API docstring extraction directly from source code.
  - Added `docs` dependency group (`mkdocs-material>=9.5`, `mkdocstrings[python]>=0.24`, `pymdown-extensions>=10.7`) to `pyproject.toml`.
  - Added `site/` to `.gitignore`.
- **Created Complete 17-Page Technical Documentation Hierarchy**:
  - `docs/index.md`: System architecture, water cycle Mermaid diagram, core capabilities, and quick Python simulation example.
  - `docs/getting-started.md`: Build/install prerequisites, lumped simulation, multi-subbasin distributed modeling, and CLI quickstarts.
  - `docs/concepts/architecture.md`: Mathematical coupling across HRUs, Aquifers, and Reaches; Reach DAG topological level sets; 2D lateral Darcy flow; stream-aquifer exchange; mass conservation verification.
  - `docs/concepts/presets.md`: Full specification, soil layering, and calibration bounds for the 6 canonical models (`hec_hms`, `vic`, `wrf_hydro`, `swat`, `topmodel`, `hbv`).
  - `docs/physics/overview.md`: 12-stage sequential execution pipeline, stage compatibility table, mass invariants, and schema querying.
  - `docs/physics/atmospheric-canopy-snow.md`: Rain/snow partitioning (`threshold`, `linear_ramp`, `wet_bulb`), canopy interception (`bucket`, `rutter`), snowpack energy balance/melt, and Penman-Monteith/Priestley-Taylor/Hargreaves ET with monthly LAI/albedo phenology.
  - `docs/physics/infiltration-transform.md`: Infiltration formulations (VIC $b$-curve, Green-Ampt, SCS Curve Number, Initial & Constant, Noah-MP Schaake, SWAT CN, TOPMODEL saturation-excess, HBV $\beta$, Richards 1D) and overland transforms (SCS UH, Clark UH, SWAT surlag, custom UH).
  - `docs/physics/subsurface-groundwater.md`: Brooks-Corey and Van Genuchten percolation, ARNO nonlinear baseflow, unconfined water table vs. karst dual-porosity aquifers, 2D lateral Darcy networks, and bidirectional stream-aquifer conductance.
  - `docs/physics/routing.md`: Muskingum-Cunge, classic Muskingum, Kinematic Wave, Level-Pool reservoir hydraulics (spillway weir + orifice / Modified Puls table), and channel diversions.
  - `docs/guides/declarative-config.md`: Complete TOML/JSON schema, `drip-run` CLI, and automated connectors for USGS NWIS, Open-Meteo, and EPA NHDPlus REST services.
  - `docs/guides/distributed-modeling.md`: Subbasin discretization, land-cover mosaic tiles (`land_cover_profiles()`), elevation snow bands with temperature lapsing, and indexed parameter setting (`<param>_<idx>`).
  - `docs/guides/calibration-diagnostics.md`: Dynamically Dimensioned Search (DDS) algorithm, hydrological efficiency signatures (KGE, NSE, $r$, $\alpha$, $\beta$, PBIAS), automated error diagnosis, and synthetic design storms (`drip.design_storm`).
  - `docs/guides/differentiable-neural.md`: Candle-based pure-Rust tensor backend, smooth surrogate operators (`smooth_gate`, `softplus`, `softmin`, `smooth_bucket_step`), and multi-gauge neural regionalization (`NeuralTrainer`).
  - `docs/guides/ai-and-mcp.md`: Automated basin design (`drip.ai.design_model`), hydrograph diagnostics, and `drip-mcp` Model Context Protocol server.
  - `docs/examples/paint-rock-basin.md`: Real-world karst watershed case study (NHDPlus catchments, distributed calibration, physics ensemble comparison, and neural regionalization with embedded figures).
  - `docs/examples/hec-hms-verification.md`: Exact identity benchmarks against USACE HEC-HMS theoretical equations and 48-hour flood simulations.
  - `docs/reference/python-api.md`: Comprehensive signatures and return dict documentation for Python classes (`Model`, `ModelConfig`, `NeuralTrainer`) and factory functions.
  - `docs/reference/parameter-catalog.md`: Searchable tables of all HRU, Aquifer, and Reach parameters with units, bounds, and defaults.
  - `docs/reference/cli-reference.md`: Subcommands, options, and usage examples for `drip-run`, `drip-mcp`, and `drip-cli`.
- **Adopted Kel Markert's Writing Persona & Eliminated AI Slop**:
  - Re-wrote and edited all documentation pages and `README.md` to remove AI fluff, marketing puffery, colon reveals, and throat-clearing.
  - Emphasized direct, pragmatic-academic framing grounded in physical hydrology, mass balance conservation, and developer-first computational ergonomics.
- **Verification**:
  - Verified clean compilation with `mkdocs build --strict` (0 warnings/errors).
  - Verified test suite pass with `pytest tests/` (42 passed).

### Declarative Configuration Engine, VIC Elevation Bands & CLI Runner (`drip-run`)
- **Added Declarative Config Module (`python/drip/config.py`)**:
  - Implemented `build_from_config(config_or_path, base_dir=None)`: builds and parameterizes `drip.Model` instances directly from `.toml`, `.json`, or Python dictionaries. Supports presets, explicit `[physics]` stage overrides, and natural language catchment descriptions (`drip.ai.design_model`).
  - Implemented `run_from_config(config_or_path)`: executes complete modeling workflows, including weather forcing ingestion, streamflow observation alignment, automated DDS parameter calibration, simulation execution, and artifact exporting.
  - Implemented `load_config(source)`: parses TOML/JSON files, strings, or dicts with automatic base directory resolution for relative file paths.
- **Added Dynamic Data Source Connectors**:
  - *Local Tables & GIS*: Ingests subbasin and reach network geometries from CSV and GeoJSON. Automatically infers downstream reach DAG connectivity from topological nodes (`fromnode` $\to$ `tonode` $\to$ `downstream`) when `downstream` is omitted.
  - *Wide & Long Table Discretization*: Unpacks wide `lc_*` columns in subbasins CSV/GeoJSON into land cover tiles, and joins external relational `land_covers_file` and `elevation_bands_file` tables.
  - *Web Services*: Built-in HTTP clients for USGS NWIS daily streamflow (`waterservices.usgs.gov`), Open-Meteo daily weather archive (`archive-api.open-meteo.com`), and EPA NHDPlus REST services (`watersgeo.epa.gov`).
  - *Design Storms*: Integrates synthetic storm hyetographs (`drip.design_storm` for SCS Type I, IA, II, III and alternating block).
  - *Gridded NetCDF*: Ingests gridded weather data using lazy `xarray` import with automatic spatial domain averaging across latitude/longitude coordinates.
- **Added VIC Elevation Bands & Temperature Lapsing**:
  - Extended `create_distributed_model()` in `python/drip/__init__.py` to accept `elevation_bands` alongside `land_covers`, disaggregating subbasins into $K \times M$ HRUs with scaled areas $A_{k,m} = A_i \cdot f_{\text{lc}, k} \cdot f_{\text{band}, m}$.
  - Added temperature lapse adjustments across elevation bands by computing $\Delta z = z_{\text{band}} - z_{\text{ref}}$ and offsetting `snow_t_thresh_c_{hru_idx}` by $+\Gamma \cdot \Delta z / 1000.0$, accurately modeling elevation-dependent rain/snow partitioning and degree-day melt using a single 1D weather forcing series.
  - Exposed `snow_t_thresh_c` and `elevation_m` in `PyModel::set_param` in `crates/drip-py/src/lib.rs`.
- **Added Target Reach Calibration & Output Routing**:
  - Added optional `reach_idx: int | None = None` parameter to `drip.ai.calibrate()`, enabling multi-reach distributed models to calibrate against any interior gauge or outlet reach.
  - Added `reach_idx` parameter support in `[observations]` and `[output]` config sections to evaluate metrics and export hydrographs for specific reach gauges.
- **Added CLI Runner & Packaging**:
  - Registered console script `drip-run = "drip.config:main"` in `pyproject.toml` for command-line execution (`drip-run <config.toml>`).
  - Added `examples/paint_rock.toml` demonstrating distributed NHDPlus + Open-Meteo + USGS simulation.
  - Added 9 integration tests in `tests/test_config.py` verifying lumped/distributed TOML/JSON parsing, GeoJSON flowlines, CSV tables, elevation bands, calibration, and CLI execution.
- **Bug Fixes**:
  - *Base Directory Preservation*: Fixed bug where `run_from_config` passed a raw dictionary to `build_from_config`, losing the config file's base directory context and causing relative data paths to fail.
  - *Empty/String Reach Downstream*: Handled empty string, negative, and string values (`""`, `"-1"`, `"none"`, `"null"`) in reach downstream fields to prevent PyO3 integer conversion panics.
  - *Parameter Whitelist Protection*: Added `VALID_HRU_PARAMS` filter in `create_distributed_model()` to prevent arbitrary GIS attributes (`huc_12`, `lc_*`, `comid`) from causing spurious `KeyError: Unknown parameter name` failures.
- **Added Pre-Canned Model Presets (`ModelPreset`)**:
  - Implemented `ModelPreset` enum in `crates/drip-core/src/config.rs` and `drip-py` for 6 canonical architectures: `hec_hms`, `vic`, `wrf_hydro`, `swat`, `topmodel`, and `hbv`.
  - Added `ModelConfig::from_preset()` and `DripModel::from_preset()` configuring physics stages, literature-standard soil layer profiles (Noah-MP 4-layer `[0.1, 0.3, 0.6, 1.0]`m, VIC 3-layer `[0.1, 0.3, 1.5]`m, SWAT 4-layer `[0.05, 0.25, 0.7, 1.0]`m), and standard parameter defaults.
  - Added `drip.presets()` Python discovery dictionary providing model descriptions, default timesteps, and recommended calibration parameter bounds.
  - Added CLI `--preset` support in `crates/drip-cli/src/main.rs` for `drip init-config` and `drip run`.
- **Added Specific Model Physics Formulations**:
  - `InfiltrationOption::NoahMpSchaake`: NCAR WRF-Hydro / NOAA NWM Schaake (1996) infiltration runoff partitioning ($I_{\max} = D(1 - e^{-k_{\text{dt}} \Delta t})$, $Q = P^2 / (P + I_{\max})$) using `noah_refkdt`.
  - `InfiltrationOption::SwatCurveNumber`: Continuous soil-water retention $S(SW)$ scaling with root-zone water content relative to field capacity and porosity.
  - `InfiltrationOption::TopmodelSaturation`: Saturation-excess overland flow across dynamic saturated contributing area $A_c = \min(1, \exp(-S_{\text{def}}/m))$.
  - `InfiltrationOption::HbvBeta`: Non-linear soil routine partitioning excess rainfall via $\Delta Q = P \cdot (SM / FC)^\beta$.
  - `PercolationOption::SwatStorageRouting`: SWAT travel-time unsaturated layer percolation ($\text{perc}_i = (SW_i - FC_i)(1 - \exp(-\Delta t / TT_i))$).
  - `TransformOption::SwatSurfaceLag`: SWAT overland routing storage delay ($Q = (Q_{\text{in}} + S_{\text{prev}})(1 - \exp(-\text{surlag} \cdot \Delta t / T_c))$).

### Sub-Grid Land Cover Heterogeneity & Mosaic Tiles
- **Added Land Cover Representation to `HruParams`**:
  - Added `root_fractions: Vec<f64>` and `land_cover: String` to `HruParams`.
  - Updated `physics/et.rs` (`partition_aet`) to use layer-specific root fractions for vertical transpiration extraction instead of hardcoded depth decay.
  - Added canonical land cover profile library in `python/drip/__init__.py` (`drip.land_cover_profiles()`) for `forest`, `grassland`, `cropland`, `urban`, `bare_soil`, and `wetland`.
- **Added Automatic Sub-Grid Mosaic Expansion**:
  - Extended `create_distributed_model()` to parse `land_covers` / `tiles` per subbasin, automatically expanding each tile into a distinct HRU with scaled area and land-cover physical parameters.
  - Updated `crates/drip-core/src/engine.rs` to aggregate lateral runoff and deep percolation recharge across multiple land cover HRUs sharing a cell/reach/aquifer using area-weighted volume conservation.

### Dynamic Monthly Vegetation Phenology (LAI & Albedo)
- **Added 12-Month Phenology Parameters**:
  - Added `monthly_lai: Vec<f64>` and `monthly_albedo: Vec<f64>` to `HruParams`.
  - Added `month: Option<u8>` to `Forcing` and automated elapsed simulation time tracking in `DripModel`.
  - Exposed `model.set_monthly_lai(hru_idx, values)` and `model.set_monthly_albedo(hru_idx, values)` in Python bindings.
- **Wired Dynamic Phenology into Physics Stages**:
  - `physics/canopy.rs`: Scaled maximum canopy storage capacity dynamically with current month LAI ($S_{\max}(m) \propto LAI(m)$), releasing senescent foliage water as throughfall without violating conservation.
  - `physics/et.rs`: Used $(1 - \alpha(m))$ in Priestley-Taylor and Penman-Monteith for net solar radiation absorption, and Beer-Lambert canopy extinction ($f_{\text{veg}} = 1 - e^{-0.5 \cdot LAI}$) for partitioning active transpiration vs topsoil evaporation.

### HEC-HMS Full Replication, Verification & Bug Fixes
- **Added HEC-HMS Components**:
  - `TransformOption::ScsUnitHydrograph`: Standard NRCS 484 dimensionless curvilinear hydrograph convolution.
  - `TransformOption::ClarkUnitHydrograph`: Dimensionless time-area translation + linear reservoir attenuation.
  - `InfiltrationOption::InitialConstant`: Initial abstraction capacity + steady-state loss rate.
  - `RoutingOption::Muskingum`: Classical constant-parameter routing ($K, X$).
  - `RoutingOption::LevelPoolReservoir`: Coupled broad-crested spillway weir + orifice, and Modified Puls storage table routing.
  - Directly connected impervious area (`impervious_fraction`).
  - Reach flow diversions (`diversion_threshold_m3_s`, `diversion_fraction`, `diversion_max_m3_s`) with DAG level-set cycle validation.
  - Synthetic design storm generator (`drip.design_storm`) for SCS 24-hr Type I, IA, II, III and alternating block.
- **Fixed Continuous SCS Curve Number Accounting**:
  - Added `event_precip_mm` to `HruState` so Curve Number tracks cumulative storm rainfall $P_{\text{cum}}$, computing incremental excess $\Delta Q = Q(P_{\text{cum}}) - Q(P_{\text{cum, prev}})$ matching HEC-HMS continuous storm loss.
- **Fixed Hydrograph Tail Discrepancy & Reach Initial Conditions**:
  - Identified that continuous soil percolation with `groundwater="passive"` discharged baseflow into reaches during flood events, whereas HEC-HMS event mode assumes `Baseflow: None`. Aligned test setup using `groundwater="linear_reservoir"` with `baseflow_k=0.0`.
  - Added `initial_reach_flow_m3_s` and `initial_reach_storage_m3` parameters to `set_param`, allowing event reaches to initialize with zero antecedent flow ($Q_0 = 0, S_0 = 0$).
  - Result: Perfect match between `drip` and HEC-HMS ($R^2 = 1.000000$, $\text{NSE} = 0.999995$, $\text{KGE} = 0.999292$, tail difference $0.000\text{ m}^3/\text{s}$). Verified in `tests/test_hms_verification.py` and `examples/verify_hms_replication.py`.
- **Added Automated 1 km Data Acquisition (`examples/setup_utah_basin_1km.py`)**:
  - Ingests USGS 3DEP 1 km DEM across Lat [39.75, 40.75], Lon [-112.25, -110.85].
  - Rasterizes 90 EPA NHDPlus HUC-12 catchment boundaries into a 7,258 active 1 km cell mask.
  - Downloads 6 water years (WY 2019–2024, 2,192 daily timesteps) of GridMET NetCDF forcings (`precip_mm`, `temp_c`, `solar_rad`, `vapor_press`, `wind_speed`) and bilinearly interpolates to 1 km.
  - Ingests daily USGS NWIS observations for natural-flow headwater gauges: Upper Provo (10154200), American Fork (10164500), Hobble Creek (10153100), and Spanish Fork (10150500).
- **Added Multi-Gauge Gridded Simulation & Calibration (`examples/calibrate_utah_basin_vic_1km.py`)**:
  - Implemented 1 km 2D VIC simulation with spatial infiltration $b$-grid and Clark unit hydrograph overland routing.
  - Calibrated against USGS streamflow observations across WY 2020–2024.
  - Generates 2D spatial maps of DEM, WY 2023 peak SWE, mean annual ET, and root-zone soil moisture (`examples/utah_basin_vic_1km_results.png`).
- **Added SNOTEL Snow Component Verification (`examples/verify_snotel_swe.py`)**:
  - Ingests daily SWE observations from 6 NRCS SNOTEL stations across the Wasatch and Uinta Mountains.
  - Evaluates simulated 1 km SWE against observations, confirming Pearson $r = 0.88\text{–}0.985$ and NSE up to $0.931$ (`examples/utah_snotel_swe_comparison.png`).
- **Fixed Meteorological Double-Lapsing**:
  - Removed redundant manual $-6.2^\circ\text{C/km}$ temperature lapse rate from GridMET downscaling, eliminating a 50+ day premature-melt delay.
- **Fixed HUC-12 Drainage Catchment Mappings**:
  - Re-mapped American Fork (`1602020108*`) and Bench Creek (`160202030202`) to match published USGS drainage areas to within 5–7%.
- **Fixed Rectangular Urban Land-Cover Artifact**:
  - Removed hardcoded coordinate bounding box for Provo/Orem urban corridor in `setup_utah_basin_1km.py`, restoring continuous elevation-based land-cover gradients on ET and soil moisture maps.
- **Added Physical Water Management Rules**:
  - Parameterized Pacificorp Upper Powerplant flume diversion on American Fork (`diversion_threshold_m3_s_2 = 0.20`, `diversion_fraction_2 = 0.35`), improving full 5-year KGE to $0.892$ ($r = 0.901$).
  - Parameterized Spanish Fork diversion and accounted for Strawberry Valley Project / CUP transbasin summer irrigation deliveries.

### Gridded Multi-Reach Routing & Fast Calibration Mode
- **Updated `crates/drip-py/src/lib.rs` and `python/drip/__init__.py`**:
  - Added multi-reach DAG support to `create_grid_model()` via `cell_to_reach`, `downstream_reaches`, `reach_lengths_m`, `reach_widths_m`, and `reach_slopes`.
  - Added `return_grids: bool = True` option to `Model.run()` to skip assembling heavy 3D output arrays (`[T, ny, nx]`) during high-iteration calibration loops.
  - Always emit `reach_streamflow_m3_s` (`[T, N_reach]`) in gridded models when reaches are defined.
- **Updated `python/drip/config.py`**:
  - Extended NetCDF forcing loader to extract full VIC variables (`solar_rad`, `vapor_press`, `wind_speed`, `pet`, `months`).
  - Fixed ndarray boolean ambiguity bug in `_load_grid()` (`if grid is None:`).
  - Supported list-of-dicts in `reaches_file` and `subbasins_file`.

### Core Physics Engine, Physics Playground & Architecture (`crates/drip-core`, `crates/drip-cli`, `crates/drip-py`)
- **Workspace Architecture**:
  - Initialized Cargo workspace with `crates/drip-core` (pure Rust simulation engine), `crates/drip-cli` (CLI binary), and `crates/drip-py` (PyO3 C-extension), alongside `pyproject.toml` with `maturin` build backend.
  - Designed operator-splitting pipeline with static enum dispatch implementing a common `step()` interface, combining runtime configurability with static compilation speed and SIMD vectorization.
  - Implemented 1D contiguous HRU array coupled to topologically sorted Reach DAG with level-set parallelism via Kahn's algorithm (`crates/drip-core/src/network.rs`).
  - Implemented domain-wide mass balance accounting ($\Delta S = P - \text{ET} - Q_{\text{out}} \pm \epsilon$), verified to machine precision ($\epsilon < 10^{-6}\text{ mm}$).
  - Implemented self-describing parameter metadata registry (`ParameterMeta`), physical constraints validator (`validate_params`), and JSON schema exporter (`export_catalog_json`).
- **Core Process Formulations (`crates/drip-core/src/physics/`)**:
  - `rain_snow.rs`: `Threshold`, `LinearRamp`, and `WetBulb` (psychrometric wet-bulb temperature via Stull empirical formula).
  - `canopy.rs`: `Bucket` (LAI storage threshold) and `Rutter` (exponential drainage + free throughfall).
  - `snow.rs`: `TempIndex` (degree-day melt), `TempIndexRad` (radiation-enhanced melt), and `EnergyBalance2Layer` (skin/pack balance, albedo decay, cold content, refreezing).
  - `et.rs`: `PenmanMonteith` (FAO-56 aerodynamic/canopy resistance), `PriestleyTaylor`, `Hargreaves` (temperature-range extraterrestrial radiation), and `Passthrough`.
  - `infiltration.rs`: `VicVariableInfiltration` (Pareto $b$-curve saturation excess), `GreenAmpt` (wetting front suction head), `Richards1DFiniteVol`, and `CurveNumber`.
  - `percolation.rs`: `BrooksCorey` ($K(\theta) = K_{\text{sat}} S_e^{(2+3\lambda)/\lambda}$), `VanGenuchten` (Mualem-van Genuchten polynomial), and `LinearBucket`.
  - `baseflow.rs`: `Arno` (Franchini & Pacciani linear + non-linear threshold), `Topmodel` ($\ln(a/\tan\beta)$ exponential recession), `LinearReservoir`, and `PowerLaw`.
  - `groundwater.rs`: `Passive`, `LinearReservoir`, `NonlinearPowerLaw`, `UnconfinedWaterTable` (water table depth with capillary fringe rise), `KarstDualPorosity` (conduit + matrix exchange), `DarcyNetwork` (2D finite-volume Darcy across adjacency links), and `RiverbedConductance` (bidirectional gaining/losing exchange).
  - `routing.rs`: `MuskingumCunge` (variable-parameter diffusive wave), `ImpulseResponse` (Lohmann unit hydrograph convolution), `KinematicWave`, and `LumpedLag`.
- **Command-Line Interface (`crates/drip-cli`)**:
  - Implemented `drip schema` (emits full physics and parameter schema as JSON), `drip init-config` (generates template TOML), and `drip run` (runs multi-threaded simulations directly from CSV forcings).
- **Python Bindings (`crates/drip-py`, `python/drip`)**:
  - Exposed `Model`, `ModelConfig`, and `schema()` via PyO3, releasing the Python GIL during simulation execution.
  - Implemented `drip.ai.design_model` (translates natural language catchment descriptions into `ModelConfig` via structured LLM prompt with zero-dependency rules fallback).
  - Implemented `drip.ai.diagnose` (calculates KGE, NSE, Pearson $r$, PBIAS, $\alpha$ variability, $\beta$ bias, and outputs diagnostic error attribution).
  - Implemented `drip.ai.calibrate` using Dynamically Dimensioned Search (DDS; Tolson & Shoemaker, 2007).
  - Implemented native stdio Model Context Protocol (MCP) server `drip-mcp` (`python/drip/mcp.py`) exposing catalog discovery, simulation, and evaluation tools.

### Paint Rock River Case Study, Hydrography Extraction & Calibration
- **Lumped Basin Calibration (USGS 03574500)**:
  - Ingested daily streamflow observations for Paint Rock River near Woodville, AL (`03574500`) and Open-Meteo weather forcings (WY 2023: Jan 1 – Jun 30).
  - Identified and fixed lumped aquifer area scaling bug (`area_m2` on `AquiferParams`) and cold-start initial storage shock (`initial_gw_storage_mm`).
  - Configured actual channel reach geometry ($L = 65\text{ km}, W = 35\text{ m}, S_0 = 0.0008$) and calibrated lumped model via DDS: KGE improved from `-8.807` to `0.615`, NSE to `0.426`, PBIAS to `+3.6%`, Pearson $r$ to `0.668`.
  - Authored `examples/paint_rock_river.py` and generated publication-grade dual-panel hydrograph with inverted hyetograph (`examples/paint_rock_hydrograph.png`).
- **Distributed Modeling & Indexed Parameter Setting**:
  - Extended `PyModel` with `set_param()` supporting indexed parameter keys (`<param>_<subbasin_idx>`, e.g. `vic_b_infilt_0`, `karst_conduit_k_3`) and `get_hru_param()`.
  - Added `Model.distributed()` static constructor and high-level `drip.create_distributed_model()`.
  - Discretized Paint Rock River into subbasins with reach DAG routing and 2D lateral Darcy links: multi-subbasin calibration improved KGE to `0.669`, NSE to `0.483`, $r = 0.708$, PBIAS to `+0.3%`.
- **Exact NHDPlus Hydrography Extraction**:
  - Developed `examples/extract_nhd_hydrography.py` querying the official EPA/USGS NHDPlus v2.1 REST API (`watersgeo.epa.gov`).
  - Replaced estimated schematic bounding boxes with 10 official HUC-12 catchment boundary polygons (`paint_rock_nhd_subbasins.geojson`) and 141 stream reach flowlines with surveyed lengths and bed slopes (`paint_rock_nhd_flowlines.geojson`).
  - Rebuilt and re-ran distributed simulation directly on the 10-catchment NHDPlus network: NSE improved to `0.542`, $r = 0.741$.
- **Multi-Gauge Simultaneous Calibration**:
  - Discovered and integrated upstream headwater gauge **USGS 03574100 (Estill Fork at Estillfork, AL - Reach 2)** alongside outlet gauge **USGS 03574500 (Woodville - Reach 9)**.
  - Formulated multi-objective fitness function $J = 0.5 \cdot KGE(\text{Estill}) + 0.5 \cdot KGE(\text{Woodville})$.
  - Evaluated 500 multi-reach simulations in 1.36s: Estill Fork KGE improved from `0.427` to `0.491`, Woodville KGE to `0.610`, NSE to `0.515`.
  - Authored `examples/calibrate_multi_gauge.py` and generated dual-gauge hydrograph (`examples/paint_rock_multi_gauge_hydrograph.png`).
- **Physics Hypothesis Ensemble Testing**:
  - Tested and calibrated 5 distinct structural architectures on Paint Rock River:
    1. Karst Dual-Porosity + VIC + Muskingum (Rank #1, KGE `0.656`, NSE `0.516`)
    2. TOPMODEL Baseflow + Linear Aquifer (Rank #2, KGE `0.511`, NSE `0.395`)
    3. Van Genuchten Soil + Nonlinear Aquifer (Rank #3, KGE `0.305`, NSE `-0.317`)
    4. Unconfined Water Table + Rutter Canopy (Rank #4, KGE `0.284`, NSE `0.345`)
    5. Green-Ampt + Karst + Kinematic Wave (Rank #5, KGE `0.245`, NSE `-0.530`)
  - Authored `examples/physics_ensemble_calibration.py` and comparative hydrograph figure (`examples/physics_ensemble_comparison.png`).

### Differentiable Neural-Physics Engine ($\delta\text{-drip}$)
- **Candle Integration & Smooth Differentiable Surrogates (`crates/drip-core/src/diff/`)**:
  - Integrated HuggingFace `candle-core = "0.11"` and `candle-nn = "0.11"` in `crates/drip-core` and `crates/drip-py`.
  - `diff/smooth.rs`: Implemented numerically stable softplus $\text{softplus}(x, \beta) = \text{relu}(x) + \frac{\ln(1 + e^{-\beta|x|})}{\beta}$ (stable for all $x \in (-\infty, \infty)$ with no exponential overflow), `softmin`, `smooth_gate`, and mass-conserving `smooth_bucket_step`.
  - `diff/nn.rs`: Implemented pure Rust `ParameterNet` (MLP) mapping static subbasin attributes ($X \in \mathbb{R}^{N_{\text{hru}} \times F}$) through scaled sigmoid activations to strictly bounded physical parameters ($P = Bounds_{\min} + (Bounds_{\max} - Bounds_{\min}) \odot \sigma$).
  - `diff/trainer.rs`: Implemented `DiffTrainer` with pure Rust `AdamW` optimizer and differentiable multi-gauge KGE loss ($\mathcal{L} = \sum w_g \cdot (1 - KGE_g)$).
  - `crates/drip-py/src/lib.rs`: Exposed `NeuralTrainer` with `.train()` (releasing Python GIL), `.predict_parameters()`, and `.simulate()`.
- **Diagnosed and Fixed Neural Discrepancy & Missing Early Peaks**:
  - *Identified Missing Evapotranspiration*: Early prototype lacked an ET step, trapping 100% of rain in the model and compounding outflow to 3,500 m³/s. Added differentiable temperature PET and canopy/soil AET extraction.
  - *Identified Unstable Routing*: Replaced linear storage damping feedback with mass-conserving Muskingum-Cunge routing ($Q_t = C_1 I_t + C_2 I_{t-1} + C_3 Q_{t-1}$ where $C_1 + C_2 + C_3 = 1.0$).
  - *Restored Early January Peaks*: Identified that single-bucket infiltration required filling a 140 mm deficit before generating runoff, while an excessive 16 mm canopy bound swallowed light rains. Implemented continuous differentiable **VIC Partial-Area Saturation Curve** ($R = P \cdot [1 - (1 - S/S_{\max})^b]$), tightened winter leaf-off canopy bounds ($[1.5, 4.0]\text{ mm}$), and initialized winter soil to field capacity ($55\text{ mm}$).
  - *Result*: Early January peaks restored synchronously; Estill Fork KGE = `0.626`, Woodville KGE = `0.478`, Woodville NSE = `0.477`, multi-gauge loss converged to `0.452`. Authored `examples/neural_paint_rock.py` and `examples/paint_rock_neural_results.png`.
- **Modularized Full Differentiable Physics Catalog**:
  - Generalized `DiffDripModel` and `NeuralTrainer` to accept `ModelConfig`, making all 8 process stages fully differentiable and selectable at runtime: Canopy (`Bucket`, `Rutter`), Snow (`TempIndex`, `TempIndexRad`, `EnergyBalance2Layer`), Infiltration (`VicVariableInfiltration`, `GreenAmpt`, `CurveNumber`), Percolation (`BrooksCorey`, `VanGenuchten`, `LinearBucket`), Baseflow (`Arno`, `Topmodel`, `LinearReservoir`, `PowerLaw`), Groundwater (`KarstDualPorosity`, `UnconfinedWaterTable`, `LinearReservoir`, `NonlinearPowerLaw`, `Passive`), and Routing (`MuskingumCunge`, `KinematicWave`, `ImpulseResponse`, `LumpedLag`).
  - Added unit test `test_neural_trainer_modular_physics` verifying that custom differentiable configurations execute and remain differentiable with non-zero gradients.

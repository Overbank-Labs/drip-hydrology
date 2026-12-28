# Changelog

All notable changes to `drip` (`drip-hydrology` on PyPI and `crates.io`) are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

## [0.1.0] - 2026-12-28

### Added
- **Modular Physically-Based Hydrology Engine (`drip-hydrology`)**:
  - 12 interchangeable process stages spanning rain/snow partitioning, canopy interception (`Bucket`, `Rutter`, `Gash`, `ModifiedRutter`), snowpack & glacier dynamics (`TempIndex`, `TempIndexRad`, `EnergyBalance2Layer`, `HbvSnow`), evapotranspiration (`PenmanMonteith` FAO-56, `PriestleyTaylor`, `Hargreaves`, `Passthrough`), infiltration (`VicVariableInfiltration`, `GreenAmpt`, `CurveNumber`, `InitialConstant`, `NoahMpSchaake`, `SwatCurveNumber`, `TopmodelSaturation`, `HbvBeta`, `Richards1DFiniteVol`, `WflowSbm`), vadose percolation (`BrooksCorey`, `VanGenuchten`, `LinearBucket`, `SwatStorageRouting`, `WflowSbm`), vadose baseflow (`Arno`, `Topmodel`, `LinearReservoir`, `PowerLaw`, `WflowSbm`), overland transforms (`ScsUnitHydrograph`, `ClarkUnitHydrograph`, `CustomUnitHydrograph`, `SwatSurfaceLag`, `KinematicWave`, `Passthrough`), groundwater (`Passive`, `LinearReservoir`, `NonlinearPowerLaw`, `UnconfinedWaterTable`, `KarstDualPorosity`, `WflowSbm`), 2D lateral subsurface flow (`DarcyNetwork`, `TopographicBoussinesq`), stream–aquifer exchange (`OneWayGaining`, `RiverbedConductance`), and topological DAG reach/reservoir routing (`Muskingum`, `MuskingumCunge`, `KinematicWave`, `LumpedLag`, `ImpulseResponse`, `LevelPoolReservoir`).
  - Canonical model presets: `hec_hms`, `vic`, `wrf_hydro`, `swat`, `topmodel`, `hbv`, and `wflow_sbm`, with sub-grid land-cover mosaic tiles, elevation bands with uniform air-temperature lapsing, monthly LAI/albedo phenology, and per-HRU / per-reach overrides.
  - Strict domain-wide mass-balance auditing ($\Delta S = P - \text{ET} - Q_{\text{out}} \pm \epsilon$, $< 10^{-4}\ \text{m}^3$) with open-boundary accounting (`external_inflow_m3`, `diversion_outflow_m3`, `deep_leakage_m3`).
- **Operational Water Management & Sub-Daily Diurnal Physics**:
  - Calendar `timestamps` (`datetime64`, ISO-8601, epoch) driving exact FAO-56 day-of-year extraterrestrial radiation and sub-daily half-cosine diurnal solar weighting.
  - Reach boundary inflows (`reach_inflows`), time-varying scheduled diversions (`reach_diversions`), and managed rule-curve reservoirs (`reservoir_target_storage_m3`, `reservoir_min_release_m3_s`, `reservoir_max_release_m3_s`, `reservoir_releases`, and `reservoir_direct_atmosphere`).
- **Multi-Core & Cluster Parallelism**:
  - Scoped Rayon parallelism across HRUs, D8 overland waves, aquifers, Darcy networks, and reach DAG level sets with bit-identical single- vs. multi-thread determinism (`< 1e-12`).
  - Native GIL-free `Model.run_batch()` parameter ensembles, dynamic `num_threads` / `DRIP_NUM_THREADS` controls, inline 4-layer `SmallVec` + `[f64; 12]` layouts, zero-copy `NumpyForcingView`, and validated `pickle` serialization.
  - Zero-MPI hydrological sub-basin DAG partitioner (`drip.cluster`) executing across threads, `spawn` processes, Dask, and Ray with `< 1e-11` monolithic equivalence.
- **Python API, Geospatial I/O, Calibration & MCP**:
  - Lean NumPy-only default wheels (optional `diff` Cargo feature for Candle differentiable neural regionalization; `drip.HAS_DIFF`).
  - Unified `Model.set_param(name, value, idx=None)` / `set_params()`, dict-compatible `SimulationResult`, and `SCHEMA_VERSION = 1` validation across state JSON, pickle, and TOML/JSON configs.
  - Dedicated `drip.metrics` (`calculate_signatures`, `diagnose`), `drip.calibration` (multi-gauge weighted objectives, spatial `@zone` masks, multiplicative `__scale` tuning), `drip.io`, optional `drip.geo` (`xarray.Dataset` & bit-identical chunked Zarr/NetCDF streaming), declarative CLI (`drip` / `drip-run`), and stdio MCP server (`drip-mcp`).
- **Four-Tier Verification & Validation Suite**:
  - Closed-form analytical verification (`tests/test_physics_analytical.py`, `tests/test_hms_verification.py`), Rust conservation tests, 6-regime multi-climate benchmarks, and split-sample empirical validation on the 1 km Utah Basin (4 USGS gauges + 6 independent NRCS SNOTEL snowpack stations).

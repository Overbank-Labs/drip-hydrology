# Verification & Validation Matrix

Hydrological models earn trust through **mathematical transparency**, **exact conservation**, **execution invariance**, and **independent observational skill**—not just passing unit tests. `drip` organizes its verification and validation (V&V) suite into four explicit tiers, all reproducible from the repository.

---

## 1. Four-Tier Verification Hierarchy

| Tier | Objective | Verification Standard | Automated Suite |
| :--- | :--- | :--- | :--- |
| **Tier 1: Analytical Identity** | Confirm governing process equations match closed-form textbook and agency standards | Machine precision (`1e-10` to `1e-15`) or `< 1e-4` steady-state convergence | `tests/test_physics_analytical.py`<br>`tests/test_hms_verification.py` |
| **Tier 2: Conservation & Invariance** | Guarantee strict water continuity ($\Delta S = P - \text{ET} - Q_{\text{out}} \pm \epsilon$) and backend determinism | `< 1e-4 m³` per run (module level `< 1e-10`); `< 1e-12` thread/chunk/cluster equivalence | `cargo test -p drip-hydrology`<br>`tests/test_multithreading.py`<br>`tests/test_v1_geo_cluster.py` |
| **Tier 3: Multi-Climate & Operational Regimes** | Verify coupled hydrograph signatures across 7 presets, operational controls, and 6 hydroclimatic regimes | Realistic flood/snow/karst/arid/managed response + mass error `< 1e-4 m³` | `tests/test_model_presets.py`<br>`tests/test_v1_operational.py`<br>`tests/test_v1_multiclimate_benchmarks.py` |
| **Tier 4: Empirical Observational Validation** | Evaluate real-world skill against USGS stream gauges and NRCS SNOTEL snow pillows | Out-of-sample split-sample KGE, NSE, Pearson $r$, and independent SWE checks | [Utah Basin & SNOTEL](../examples/utah-basin-snotel.md)<br>[Paint Rock River](../examples/paint-rock-basin.md) |

---

## 2. Physics Process Verification Matrix

Every process option in `crates/drip-hydrology` is audited below. Modules verified against closed-form published equations are marked **Analytical**; modules verified strictly for mass conservation and directional physics are marked transparently so users know the exact scope of current evidence.

| Process | Formulations | Governing Reference | Verification Level | Measured Tolerance / Status |
| :--- | :--- | :--- | :--- | :--- |
| **Evapotranspiration** | `penman_monteith` | FAO-56 Paper 56 (Eq. 6, 7–8, 12–13, 21, 38–40; Examples 17 & 18) | **Analytical** + Mass + Empirical | Exact match (`rtol < 1e-10`); matches Uccle (`3.9 mm/d`) & Cabinda (`5.6 mm/d`) |
| **Evapotranspiration** | `hargreaves` | Hargreaves & Samani (1985) / FAO-56 Eq. 21 & 52 + diurnal solar | **Analytical** + Mass | Exact daily (`atol < 1e-10`); 24 h sub-daily integral within `< 0.5%` |
| **Evapotranspiration** | `priestley_taylor` | Priestley & Taylor (1972) ($\alpha = 1.26$) | **Analytical** + Mass | Exact match (`atol < 1e-10`) |
| **Root Stress** | Feddes (`wflow_sbm`) | Feddes et al. (1978) / Deltares Wflow.jl ($h_1, h_2, h_{3,\text{low/high}}, h_4$) | **Analytical** + Mass | Verified $T_p$-dependent $h_3$ stress thresholds (`crates/drip-hydrology`) |
| **Canopy** | `gash`, `bucket`, `rutter`, `modified_rutter` | Gash (1979) analytical $P'$ & Rutter drainage | **Analytical** (`gash`) + Mass (all) | Gash $P'$ & interception `atol < 1e-10`; all 4 conserve `< 1e-12` |
| **Snowpack** | `temp_index`, `temp_index_rad` | Degree-day melt & radiation-index melt | **Analytical** + Mass + **SNOTEL** | Exact degree-day (`atol < 1e-10`); 6 NRCS SNOTEL stations mean $r = 0.946$ |
| **Snowpack** | `energy_balance_2layer` | Shortwave + Brutsaert LW + bulk turbulent + sublimation + cold content + albedo decay | **Analytical** + Mass | Energy budget, melt, sublimation, & exponential albedo `atol < 1e-8` |
| **Snow & Glacier** | `hbv_snow` | HBV-96 liquid retention ($S_{\text{whc}}$), refreezing, HBV-light glacier | Mass + Regime | Strict conservation `< 1e-10`; glacier melt & refreezing verified |
| **Infiltration** | `curve_number`, `initial_constant` | USACE HEC-HMS TRM Ch. 4 / NRCS TR-55 | **Analytical** + Mass | Max diff `0.00e+00 mm` (`atol < 1e-10`) |
| **Infiltration** | `vic_variable_infiltration` | Liang et al. (1994) VIC-3L Eq. 1–4 | **Analytical** + Mass + Empirical | Exact integral across unsaturated & spill regimes (`atol < 1e-10`) |
| **Infiltration** | `green_ampt` | Mein & Larson (1973) / Chow–Maidment–Mays implicit $F(t)$ | **Analytical** + Mass | Newton-Raphson residual `< 1e-8 mm` |
| **Infiltration** | `swat_curve_number`, `noah_mp_schaake`, `hbv_beta`, `topmodel_saturation` | Neitsch et al. (2011), Schaake et al. (1996), Bergström (1992), Beven & Kirkby (1979) | **Analytical** + Mass | Exact formula identity (`atol < 1e-10`) |
| **Infiltration** | `richards_1d_finite_vol`, `wflow_sbm` | Darcy-Buckingham surface flux / Deltares Wflow SBM | Mass + Regime | Strict conservation `< 1e-12` *(external Wflow.jl golden comparison post-1.0)* |
| **Percolation** | `brooks_corey`, `van_genuchten`, `swat_storage_routing`, `linear_bucket` | Brooks & Corey (1964), Mualem–van Genuchten (1980), SWAT Eq. 2:3.2.3 | **Analytical** + Mass | Exact 1-hr drainage (`atol < 1e-10`); 24-substep daily conservation `< 1e-10` |
| **Vadose Baseflow** | `arno`, `topmodel`, `linear_reservoir`, `power_law`, `wflow_sbm` | Todini (1996) / Liang et al. (1994) two-regime ARNO; Beven & Kirkby (1979) | **Analytical** (`arno`, `topmodel`) + Mass | Exact below/at/above $d_2$ continuity (`atol < 1e-10`); all 5 conserve `< 1e-12` |
| **Groundwater & Lateral Darcy** | `linear_reservoir`, `nonlinear_power_law`, `unconfined_water_table`, `karst_dual_porosity`, `darcy_network`, `topographic_boussinesq` | Dupuit-Forchheimer unconfined $Q = KW(b_1^2 - b_2^2)/(2L)$ & Darcy network | **Analytical** (Dupuit-Forchheimer) + Mass + Empirical | Exact transfer (`atol < 1e-10`); multi-edge star Darcy & mismatched-area capillary conservation `< 1e-10` |
| **Stream–Aquifer** | `one_way_gaining`, `riverbed_conductance` | MODFLOW RIV conductance $Q = C(h_{\text{aq}} - h_{\text{stage}})$ | **Analytical** + Mass | Exact gaining & losing exchange (`atol < 1e-10`) |
| **Overland Transform** | `clark_unit_hydrograph`, `scs_unit_hydrograph`, `kinematic_wave`, `swat_surface_lag`, `custom_unit_hydrograph` | HEC-HMS Clark & SCS 484 UH; Manning sheet-flow equilibrium $h_{\text{eq}}$ | **Analytical** + Mass | Clark/SCS UH `atol < 1e-12`; Kinematic Wave equilibrium `rtol < 1e-4` |
| **Channel Routing** | `muskingum`, `muskingum_cunge`, `kinematic_wave`, `lumped_lag`, `impulse_response` | USACE EM 1110-2-1417; Cunge (1969) celerity $c = \frac{5}{3}v$; Manning normal depth | **Analytical** + Mass | Muskingum `< 2.2e-8 m³/s`; Cunge `atol < 1e-6`; KW normal depth `rtol < 1e-5` |
| **Reservoirs & Management** | `level_pool_reservoir`, boundary inflows, diversions, rule curves | Broad-crested weir $Q = C_w L H^{3/2}$, orifice $Q = C_d A \sqrt{2gH}$, Modified Puls | **Analytical** + Mass | Steady-state weir `rtol < 1e-5`, orifice `rtol < 1e-4`; rule-curve + lake atm error `< 1e-4 m³` |

!!! note "Known Validation Roadmap Beyond v1.0"
    While every process above enforces strict water mass conservation and core equations are verified analytically, two broader community benchmarks are planned post-1.0: (1) cross-model golden-output intercomparison against Deltares `Wflow.jl` and NOAA `WRF-Hydro` executables, and (2) a large-sample multi-climate observational study across the CAMELS (671 US basins) dataset.

---

## 3. Execution Equivalence & Performance Guarantees

In addition to hydrology physics, `drip` verifies that parallelism, streaming I/O, and distributed cluster partitioning never alter numerical answers:

| Property | Verification Test | Observed Agreement |
| :--- | :--- | :--- |
| **Single- vs. Multi-Thread Determinism** | `tests/test_multithreading.py` (1 vs. 4 Rayon threads with D8 overland + 2D Darcy) | Bit-identical (`max_abs_diff < 1e-12`) |
| **Batch Ensemble Fidelity (`run_batch`)** | `tests/test_multithreading.py` (parallel ensembles vs. sequential `run()`) | Exact (`atol = 1e-12`, base model untouched) |
| **Chunked `xarray`/Zarr Streaming** | `tests/test_v1_geo_cluster.py` (`run_xarray(..., time_chunk=5)` vs. monolithic) | Exact (`atol = 1e-12` on Q, SWE, SM, ET) |
| **Zero-MPI Sub-Basin Cluster DAG** | `tests/test_v1_geo_cluster.py` (4 partitions / 3 waves across threads, `spawn` processes, Dask) | Exact (`max_abs_diff < 1e-11` vs. monolithic) |
| **Pickle / Spawn Serialization** | `tests/test_multithreading.py` (mid-run `pickle` round-trip across `spawn` workers) | Exact (`atol = 1e-12`) |

### Reference Single-Node Throughput (`benchmarks/bench_throughput.py`)

Measured on a 10-core Apple Silicon workstation with the lean default release wheel (`return_grids=False`):

| Benchmark Workload | Domain Size | Wall Time | Throughput |
| :--- | :--- | :--- | :--- |
| **Gridded Daily Catchment** | 10,000 active cells × 365 days (3.65M cell-days) | **1.16 s** | **3.14M cell-days/s** |
| **Parallel `run_batch` Ensemble** | 32 members × 2,500 cells × 180 days (14.4M cell-days) | **4.65 s** | **3.10M cell-days/s** |
| **Utah Basin 1 km VIC (6 Water Years)** | 7,258 active cells × 2,192 days (15.9M cell-days, 5 reaches) | **1.83 s** *(2.32 s w/ full 3D grids)* | **8.69M cell-days/s** |

---

## 4. Curated 6-Regime Multi-Climate Benchmark Suite

`tests/test_v1_multiclimate_benchmarks.py` runs automatically in CI across six distinct hydrological regimes to guard against regressions in coupled model behavior:

1. **Alpine Snowmelt & Diversion (VIC-3L)**: 3 elevation bands (1,800–3,000 m), seasonal radiation/temperature cycle, winter SWE > 100 mm, spring freshet peak, and scheduled summer irrigation diversion.
2. **Humid Karst Limestone**: Dual-porosity conduit/matrix groundwater producing sharp storm conduit peaks alongside sustained matrix baseflow recession.
3. **Semi-Arid Monsoon & Losing Alluvial Reach**: Hourly Green-Ampt Hortonian flash flood over dry valley alluvium with active streambed transmission losses (`vol_out < 0.97 * vol_head`).
4. **Agricultural Moisture-Dependent CN & Crop Phenology (SWAT)**: Pre-wetted soil produces strictly higher runoff fraction under identical storm depth with monthly cropland LAI.
5. **Managed Rule-Curve Reservoir & Import**: 30 m³/s flood wave attenuated below the 12 m³/s gated release cap while holding the 2.0 m³/s environmental minimum flow and conserving direct lake precipitation/evaporation.
6. **Sub-Daily 15-Minute Urban Flash Flood (HEC-HMS)**: 60% impervious urban catchment peaks earlier and > 2× higher than a forested catchment under an identical 60 mm 6-hour SCS Type II storm.

---

## 5. Reproducing All Verification Checks Locally

Run the full automated verification matrix from a repository checkout:

```bash
# 1. Rust core mass-conservation, parallel, and coupled basin tests (lean & diff)
PYO3_PYTHON=$(pwd)/.venv/bin/python cargo test -p drip-hydrology
PYO3_PYTHON=$(pwd)/.venv/bin/python cargo test -p drip-hydrology --features diff

# 2. Complete Python verification suite (analytical, HEC-HMS, operational, multi-climate, cluster)
.venv/bin/pytest -v

# 3. Empirical case study scripts (offline cached data)
.venv/bin/python examples/verify_hms_replication.py
.venv/bin/python examples/calibrate_utah_basin_vic_1km.py --eval-only
.venv/bin/python examples/verify_snotel_swe.py

# 4. Reproducible single-node scaling benchmark
.venv/bin/python benchmarks/bench_throughput.py
```

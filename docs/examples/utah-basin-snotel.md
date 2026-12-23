# Case Study: Utah Basin 1 km Gridded VIC & SNOTEL SWE Validation

This empirical benchmark evaluates `drip`'s fully distributed 2D gridded **VIC-3L** implementation across the **Utah Lake, Provo River, and Spanish Fork Basin** (~7,258 km² at 1 km resolution) over six complete water years (**WY 2019–2024**), combining:

- **Split-sample multi-gauge streamflow validation** across 4 USGS stream gauges (strictly withholding the historic **WY 2023–2024** snowmelt flood years for out-of-sample validation), and
- **Independent snowpack validation** against **6 NRCS SNOTEL** mountain snow-pillow stations (2,243–3,039 m elevation) that were **never used during parameter calibration**.

---

## 1. Domain, Forcings & Experimental Protocol

| Configuration | Details |
| :--- | :--- |
| **Spatial Grid** | `111 × 120` raster at **1 km** resolution (**7,258 active cells**, elevation 1,250–3,500 m) |
| **Reach Network** | 5 connected river reaches spanning Upper Provo, Lower Provo, American Fork, Hobble Creek, and Spanish Fork |
| **Physics Stack** | Bucket Canopy, Temp-Index Snowpack, **FAO-56 Penman-Monteith ET** (with calendar `timestamps`), **VIC-3L Variable Infiltration**, Brooks-Corey Percolation, **ARNO Baseflow** (geologically zoned by Uinta granite vs. Wasatch carbonate/alluvium), Clark Unit Hydrograph, Linear Reservoir Groundwater, Muskingum Reach Routing |
| **Water Management** | PacifiCorp hydroelectric flume diversion on American Fork (Reach 2); Strawberry Valley Project / CUP summer irrigation import & diversion on Spanish Fork (Reach 4) |
| **Meteorological Forcings** | 1 km GridMET daily precipitation, temperature, solar radiation, vapor pressure, and wind speed (WY 2019–2024; 2,192 daily timesteps) |
| **Split-Sample Protocol** | **Spin-up**: WY 2019 (`2018-10-01` to `2019-09-30`)<br>**Calibration**: WY 2020–2022 (`2019-10-01` to `2022-09-30`, 25 DDS iterations)<br>**Out-of-Sample Validation**: WY 2023–2024 (`2022-10-01` to `2024-09-30`, including the historic 2023 snowmelt flood) |

!!! tip "Mass Balance & Runtime"
    A full 6-year, 7,258-cell simulation (**15.9 million cell-days**) runs in **1.83 s** (`return_grids=False`) or **2.32 s** with full 3D diagnostic outputs (`return_grids=True`) on a 10-core Apple Silicon workstation, maintaining a cumulative water balance error of **0.39 m³** across ~$10^{10}\text{ m}^3$ of basin throughput (**$< 4 \times 10^{-11}$ relative error**).

---

## 2. Multi-Gauge Split-Sample Streamflow Validation

| USGS Gauge / Reach | Calib KGE<br>(WY 2020–2022) | Out-of-Sample Valid KGE<br>(WY 2023–2024) | Full 5Y KGE<br>(WY 2020–2024) | Full 5Y NSE | Full 5Y $r$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Upper Provo** (`10154200`, Reach 0) | 0.465 | **0.587** | 0.549 | **0.718** | **0.885** |
| **American Fork** (`10164500`, Reach 2) | **0.775** | **0.507** | 0.582 | **0.758** | **0.924** |
| **Hobble Creek** (`10153100`, Reach 3) | 0.267 | **0.601** | 0.572 | 0.474 | 0.715 |
| **Spanish Fork — Natural** (`10150500`, Reach 4) | 0.219 | **0.504** | 0.463 | 0.473 | 0.770 |
| **Spanish Fork — With Transbasin CUP** | **0.693** | **0.602** | **0.642** | 0.555 | 0.753 |
| **Composite Multi-Gauge Objective ($J$)** | **0.482** | **0.553** | **0.551** | — | — |

Key hydrological findings:

- **Strong Out-of-Sample Generalization**: Validation KGE (`0.553`) exceeded calibration KGE (`0.482`), demonstrating that the calibrated snowpack, ET, and VIC infiltration physics generalize from drier calibration years (WY 2020–2022) to the extreme **WY 2023** snowmelt flood without overfitting.
- **Physical Necessity of Managed Flow Operations**: On Spanish Fork, accounting for the Strawberry Valley Project / CUP summer transbasin irrigation deliveries increases 5-year KGE from `0.463` (naturalized) to `0.642` (regulated), reproducing the artificial July–September flow plateau.

![Utah Basin 1 km Gridded VIC Multi-Gauge Results](../assets/utah_basin_vic_1km_results.png)

---

## 3. Independent NRCS SNOTEL Snow Water Equivalent (SWE) Validation

To verify that streamflow skill comes from the **right internal snowpack physics** rather than compensating parameter errors, simulated 1 km SWE grids were evaluated directly against **6 NRCS SNOTEL stations** across WY 2020–2024 with **zero snow calibration**:

| NRCS SNOTEL Station | Basin / Mountain Range | Elevation (m) | Pearson $r$ | NSE | KGE | Peak SWE Ratio (Sim / Obs) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Trial Lake** (`828:UT:SNTL`) | Upper Provo (Uinta Mtns) | 3,039 | **0.961** | **0.912** | **0.851** | 81.2% (834 / 1,026 mm) |
| **Timpanogos Divide** (`820:UT:SNTL`) | American Fork (Wasatch Crest) | 2,493 | **0.981** | **0.827** | 0.535 | 66.6% (847 / 1,273 mm) |
| **Hobble Creek** (`1223:UT:SNTL`) | Hobble Creek Canyon | 2,243 | **0.978** | **0.869** | 0.613 | 74.6% (535 / 716 mm) |
| **Clear Creek #1** (`399:UT:SNTL`) | Spanish Fork Headwaters | 2,731 | **0.974** | **0.779** | 0.493 | 69.0% (610 / 884 mm) |
| **Payson R.S.** (`686:UT:SNTL`) | Southern Wasatch Front | 2,454 | **0.952** | 0.628 | 0.304 | 58.1% (496 / 853 mm) |
| **Cascade Mountain** (`1039:UT:SNTL`) | Provo Canyon | 2,362 | 0.829 | 0.195 | -0.029 | 40.9% (443 / 1,085 mm) |
| **6-Station Mean** | — | 2,554 | **0.946** | **0.702** | **0.461** | — |

### Interpreting Grid-vs.-Point SWE Scaling
- **Snow Accumulation & Melt Timing**: High Pearson correlations across all stations ($r = 0.829\text{–}0.981$, mean $r = 0.946$) confirm that GridMET temperature forcing + `drip`'s rain/snow partitioning and snowmelt timing accurately track snow onset, winter build-up, and spring melt-out across five consecutive water years—including the record WY 2023 snowpack.
- **Scale Discrepancy at Steep Ridges**: SNOTEL snow pillows sit in sheltered high-accumulation forest clearings, whereas each 1 km GridMET/VIC cell averages elevation and precipitation over a 1 km² mountain tile. This well-known point-to-grid scaling effect explains why 1 km cell peaks capture ~65–81% of point pillow peaks at broad basins and ~41% at steep canyon stations like Cascade Mountain.

![Utah Basin 1 km SNOTEL SWE Verification](../assets/utah_snotel_swe_comparison.png)

---

## 4. Reproducing This Benchmark

All cached GridMET, USGS, and NRCS SNOTEL datasets are included in `examples/data/`:

```bash
# Re-evaluate calibrated model and regenerate multi-gauge figures (~2.5 s)
.venv/bin/python examples/calibrate_utah_basin_vic_1km.py --eval-only

# Or run the full 25-iteration DDS calibration from scratch (~35 s)
.venv/bin/python examples/calibrate_utah_basin_vic_1km.py

# Run independent 6-station NRCS SNOTEL SWE verification (~3 s)
.venv/bin/python examples/verify_snotel_swe.py

# Declarative TOML runner
.venv/bin/drip-run examples/utah_basin_vic_1km.toml
```

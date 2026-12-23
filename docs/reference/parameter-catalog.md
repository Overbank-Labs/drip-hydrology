# Physical Parameter Catalog

Complete catalog of parameters in `drip`, their physical units, standard calibration ranges, and default values.

Parameters can be modified on any `Model` instance via `model.set_param("<name>", value)` or targeted to specific spatial indices via `model.set_param("<name>_<idx>", value)`.

---

## 1. HRU Parameters (`HruParams`)

| Parameter Name | Component | Unit | Valid Range | Default | Physical Description |
|:---|:---|:---:|:---:|:---:|:---|
| `area_m2` | Domain | $\text{m}^2$ | $[1.0, 10^{10}]$ | $1.0 \times 10^6$ | Surface plan area of the HRU. |
| `elevation_m` | Domain | $\text{m}$ | $[-500, 9000]$ | $500.0$ | Mean surface elevation above sea level. |
| `temp_offset_c` | Domain | $^\circ\text{C}$ | $[-30.0, 30.0]$ | $0.0$ | Air temperature lapse offset applied to forcing temperatures (e.g., elevation bands). |
| `canopy_max_storage_mm` | Canopy | $\text{mm}$ | $[0.0, 20.0]$ | $2.0$ | Maximum water storage capacity of the vegetation canopy. |
| `canopy_drainage_coeff` | Canopy | $1/\text{h}$ | $[0.0, 1.0]$ | $0.05$ | Canopy drainage exponential decay rate (Rutter model). |
| `snow_t_thresh_c` | Snow | $^\circ\text{C}$ | $[-5.0, 5.0]$ | $0.5$ | Rain/snow separation threshold temperature. |
| `snow_melt_factor_mm_c_d` | Snow | $\text{mm}/(^\circ\text{C}\cdot\text{d})$ | $[0.5, 15.0]$ | $3.5$ | Degree-day snowmelt factor. |
| `vic_b_infilt` | Infiltration | dimensionless | $[0.001, 1.5]$ | $0.20$ | VIC variable infiltration curve shape exponent $b$. |
| `green_ampt_ksat_mm_h` | Infiltration | $\text{mm}/\text{h}$ | $[0.01, 500.0]$ | $10.0$ | Green-Ampt saturated hydraulic conductivity. |
| `green_ampt_suction_mm` | Infiltration | $\text{mm}$ | $[1.0, 2000.0]$ | $100.0$ | Green-Ampt wetting front matric suction head $\psi$. |
| `scs_curve_number` | Infiltration | dimensionless | $[30.0, 98.0]$ | $75.0$ | SCS runoff curve number for continuous event retention. |
| `impervious_fraction` | Infiltration | fraction | $[0.0, 1.0]$ | $0.0$ | Directly connected impervious area fraction. |
| `initial_loss_mm` | Infiltration | $\text{mm}$ | $[0.0, 200.0]$ | $10.0$ | Initial abstraction loss capacity for `initial_constant`. |
| `constant_loss_rate_mm_h` | Infiltration | $\text{mm}/\text{h}$ | $[0.0, 100.0]$ | $2.5$ | Constant loss rate for `initial_constant`. |
| `noah_refkdt` | Infiltration | dimensionless | $[0.1, 15.0]$ | $3.0$ | Noah-MP / WRF-Hydro infiltration scaling parameter. |
| `hbv_beta` | Infiltration | dimensionless | $[0.5, 7.0]$ | $2.0$ | HBV soil routine shape exponent $\beta$. |
| `uh_lag_hours` | Transform | $\text{hours}$ | $[0.1, 100.0]$ | $2.0$ | SCS Unit Hydrograph basin lag time $t_{\text{lag}}$. |
| `tc_hours` | Transform | $\text{hours}$ | $[0.1, 100.0]$ | $2.5$ | Clark Unit Hydrograph time of concentration $T_c$. |
| `clark_r_hours` | Transform | $\text{hours}$ | $[0.1, 100.0]$ | $3.0$ | Clark Unit Hydrograph linear storage coefficient $R$. |
| `swat_surlag` | Transform | dimensionless | $[0.1, 24.0]$ | $4.0$ | SWAT surface runoff lag coefficient. |
| `overland_manning_n` | Transform | $\text{s}/\text{m}^{1/3}$ | $[0.005, 1.0]$ | $0.15$ | Overland flow Manning roughness coefficient for `kinematic_wave`. |
| `slope` | Transform | $\text{m}/\text{m}$ | $[10^{-5}, 1.0]$ | $0.01$ | Ground surface hillslope gradient for overland sheet flow. |
| `flow_length_m` | Transform | $\text{m}$ | $[1.0, 100000.0]$ | $1000.0$ | Flow path length across grid cell. |
| `arno_d1` | Baseflow | $\text{mm}/\text{day}$ | $[0.1, 50.0]$ | $15.0$ | ARNO maximum baseflow rate. |
| `arno_d2` | Baseflow | fraction | $[0.1, 0.99]$ | $0.60$ | ARNO threshold storage fraction for nonlinear drainage. |
| `arno_d3` | Baseflow | fraction | $[0.0, 1.0]$ | $0.20$ | ARNO linear baseflow fraction at threshold $D_2$. |
| `arno_d4` | Baseflow | exponent | $[1.0, 5.0]$ | $2.0$ | ARNO nonlinear baseflow exponent. |
| `topmodel_m` | Baseflow | $\text{m}$ | $[0.001, 0.20]$ | $0.03$ | TOPMODEL subsurface transmissivity scaling parameter $m$. |
| `topmodel_ln_te` | Baseflow | $\ln(\text{m}^2/\text{h})$ | $[0.0, 10.0]$ | $3.0$ | TOPMODEL effective lateral transmissivity parameter $\ln(T_e)$. |
| `linear_interflow_k` | Baseflow | $1/\text{day}$ | $[0.001, 0.50]$ | $0.05$ | Linear vadose zone interflow drainage rate. |
| `monthly_lai` | Vegetation | $\text{m}^2/\text{m}^2$ | $[0.0, 12.0]$ | 12-month array | 12 monthly Leaf Area Index values (Jan–Dec). |
| `monthly_albedo` | Vegetation | fraction | $[0.05, 0.50]$ | 12-month array | 12 monthly surface albedo values (Jan–Dec). |

---

## 2. Aquifer Parameters (`AquiferParams`)

| Parameter Name | Component | Unit | Valid Range | Default | Physical Description |
|:---|:---|:---:|:---:|:---:|:---|
| `area_m2` | Groundwater | $\text{m}^2$ | $[1.0, 10^{10}]$ | $1.0 \times 10^6$ | Surface plan area of the aquifer cell. |
| `specific_yield` | Groundwater | $\text{m}^3/\text{m}^3$ | $[0.01, 0.45]$ | $0.15$ | Drainable porosity ($S_y$) of the unconfined aquifer. |
| `hydraulic_conductivity_m_s` | Groundwater | $\text{m}/\text{s}$ | $[10^{-8}, 10^{-2}]$ | $1.0 \times 10^{-4}$ | Saturated horizontal hydraulic conductivity. |
| `baseflow_k` | Groundwater | $1/\text{day}$ | $[0.0001, 1.0]$ | $0.02$ | Linear groundwater reservoir recession rate. |
| `baseflow_power` | Groundwater | exponent | $[1.0, 3.0]$ | $1.5$ | Exponent for nonlinear power-law baseflow ($Q = a S^b$). |
| `karst_exchange_k` | Karst | $1/\text{day}$ | $[0.001, 0.50]$ | $0.05$ | Karst conduit-to-matrix bidirectional exchange coefficient. |
| `karst_conduit_k` | Karst | $1/\text{day}$ | $[0.01, 2.0]$ | $0.25$ | Rapid conduit system stormflow discharge rate. |
| `initial_gw_storage_mm` | State | $\text{mm}$ | $[0.0, 5000.0]$ | $500.0$ | Initial dynamic groundwater storage. |

---

## 3. Reach Parameters (`ReachParams`)

| Parameter Name | Component | Unit | Valid Range | Default | Physical Description |
|:---|:---|:---:|:---:|:---:|:---|
| `length_m` | Routing | $\text{m}$ | $[10.0, 500000.0]$ | $5000.0$ | Channel reach length. |
| `slope` | Routing | $\text{m}/\text{m}$ | $[10^{-5}, 0.20]$ | $0.001$ | Channel longitudinal bed slope $S_0$. |
| `manning_n` | Routing | $\text{s}/\text{m}^{1/3}$ | $[0.015, 0.20]$ | $0.035$ | Manning channel roughness coefficient $n$. |
| `bottom_width_m` | Routing | $\text{m}$ | $[0.5, 500.0]$ | $10.0$ | Trapezoidal/rectangular channel bottom width $B$. |
| `bed_conductance_m2_s` | Stream-Aquifer| $\text{m}^2/\text{s}$ | $[0.0, 1.0]$ | $0.05$ | Streambed sediment hydraulic conductance ($K_{\text{bed}} \cdot A_{\text{bed}} / m_{\text{bed}}$). |
| `muskingum_k_hours` | Routing | $\text{hours}$ | $[0.05, 100.0]$ | $2.0$ | Muskingum travel time parameter $K$. |
| `muskingum_x` | Routing | dimensionless | $[0.0, 0.50]$ | $0.20$ | Muskingum weighting factor $X$. |
| `lag_steps` | Routing | timesteps | $[0, 1000]$ | $1$ | Pure lag delay in simulation timesteps. |
| `reservoir_area_m2` | Reservoir | $\text{m}^2$ | $[100.0, 10^9]$ | $100000.0$ | Surface pool area for level-pool reservoir routing. |
| `weir_coeff` | Reservoir | $\text{m}^{1/2}/\text{s}$ | $[0.0, 3.0]$ | $1.7$ | Broad-crested emergency spillway weir discharge coefficient. |
| `weir_length_m` | Reservoir | $\text{m}$ | $[1.0, 1000.0]$ | $10.0$ | Spillway weir crest length. |
| `weir_crest_elev_m` | Reservoir | $\text{m}$ | $[-500.0, 9000.0]$| $490.0$ | Spillway weir crest elevation. |
| `orifice_coeff` | Reservoir | dimensionless | $[0.1, 1.0]$ | $0.60$ | Low-flow outlet orifice discharge coefficient. |
| `orifice_area_m2` | Reservoir | $\text{m}^2$ | $[0.01, 100.0]$ | $1.0$ | Orifice cross-sectional area. |
| `orifice_center_elev_m` | Reservoir | $\text{m}$ | $[-500.0, 9000.0]$| $486.0$ | Orifice centerline elevation. |
| `diversion_threshold_m3_s`| Diversion | $\text{m}^3/\text{s}$ | $[0.0, 10000.0]$| $0.0$ | Streamflow threshold above which diversion begins. |
| `diversion_fraction` | Diversion | fraction | $[0.0, 1.0]$ | $0.0$ | Fraction of excess discharge diverted. |
| `diversion_max_m3_s` | Diversion | $\text{m}^3/\text{s}$ | $[0.0, 10000.0]$| $0.0$ | Maximum diversion capacity rate. |

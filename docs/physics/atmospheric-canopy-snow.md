# Atmosphere, Canopy & Snow

This page documents the formulations governing atmospheric forcing partitioning, canopy interception, snowpack dynamics, and evapotranspiration.

---

## 1. Rain / Snow Partitioning (`rain_snow`)

Total precipitation $P$ ($\text{mm}$) is partitioned into liquid rainfall $P_{\text{rain}}$ and solid snowfall $P_{\text{snow}}$.

### `threshold` (Default)
Step function based on air temperature $T$ and threshold temperature $T_{\text{thresh}}$ (`snow_t_thresh_c`, default $0.5^\circ\text{C}$):

$$P_{\text{rain}} = \begin{cases} P & \text{if } T > T_{\text{thresh}} \\ 0 & \text{if } T \le T_{\text{thresh}} \end{cases}, \quad P_{\text{snow}} = P - P_{\text{rain}}$$

### `linear_ramp`
Linear transition over a mixing zone $[T_{\text{min}}, T_{\text{max}}]$ (typically $[-1.0^\circ\text{C}, +2.5^\circ\text{C}]$):

$$f_{\text{rain}} = \operatorname{clamp}\left(\frac{T - T_{\text{min}}}{T_{\text{max}} - T_{\text{min}}}, 0, 1\right), \quad P_{\text{rain}} = P \cdot f_{\text{rain}}, \quad P_{\text{snow}} = P \cdot (1 - f_{\text{rain}})$$

### `wet_bulb`
Computes the psychrometric wet-bulb temperature $T_{\text{wb}}$ using air temperature $T$ and atmospheric vapor pressure $e_a$:

$$T_{\text{wb}} \approx T \cdot \operatorname{atan}\left(0.151977 \sqrt{RH + 8.313659}\right) + \operatorname{atan}(T + RH) - \operatorname{atan}(RH - 1.676331) + 0.00391838 \, RH^{3/2} \operatorname{atan}(0.023101 \, RH) - 4.686035$$

Partitioning is then evaluated against $T_{\text{wb}}$ with $T_{\text{thresh}} = 1.0^\circ\text{C}$, improving precipitation phase accuracy in dry, high-elevation alpine catchments.

---

## 2. Canopy Interception & Throughfall (`canopy`)

Vegetation intercepts liquid rainfall up to a maximum storage capacity $S_{\text{canopy,max}}$ (`canopy_max_storage_mm`).

### `bucket` (Default)
The canopy acts as a linear interception reservoir scaled by monthly Leaf Area Index $\text{LAI}_m$ relative to the annual mean $\overline{\text{LAI}}$:

$$C_{\text{eff}} = S_{\text{canopy,max}} \cdot \frac{\text{LAI}_m}{\overline{\text{LAI}}}$$

If rainfall $P_{\text{rain}}$ plus current storage exceeds $C_{\text{eff}}$, excess drains as throughfall:

$$\begin{aligned}
S_{\text{canopy}, t+\Delta t} &= \min(S_{\text{canopy}, t} + P_{\text{rain}}, C_{\text{eff}}) \\
P_{\text{throughfall}} &= (S_{\text{canopy}, t} + P_{\text{rain}}) - S_{\text{canopy}, t+\Delta t}
\end{aligned}$$

### `rutter`
A gap fraction $p = \text{canopy\_gap\_fraction}$ (default $0.15$) passes directly through canopy openings as direct throughfall. The remainder $(1 - p) P_{\text{rain}}$ enters canopy storage. When storage exceeds capacity $C_{\text{eff}}$, excess drains exponentially using `canopy_drainage_coeff` ($k$, in $1/\text{h}$):

$$D_{\text{drain}} = (S_{\text{canopy}} - C_{\text{eff}}) \cdot \left(1 - \exp\left(-k \cdot \frac{\Delta t}{3600}\right)\right)$$

Total throughfall reaching the ground is:

$$P_{\text{throughfall}} = p \cdot P_{\text{rain}} + D_{\text{drain}}$$

---

## 3. Snowpack Accumulation & Melt (`snow`)

The snow routine tracks snow water equivalent $\text{SWE}$ ($\text{mm}$), liquid pore water retention $W_{\text{liq}}$, snow temperature $T_{\text{snow}}$, and surface albedo $\alpha_{\text{snow}}$.

### Snow Albedo Dynamics
Fresh snowfall increases albedo toward $\alpha_{\text{max}}$ (`snow_albedo_max`, default $0.85$). In the absence of fresh snow, albedo decays exponentially toward $\alpha_{\text{min}}$ (`snow_albedo_min`, default $0.45$):

$$\alpha_{\text{snow}, t+\Delta t} = \alpha_{\text{min}} + (\alpha_{\text{snow}, t} - \alpha_{\text{min}}) \cdot \exp\left(-k_{\text{decay}} \cdot \frac{\Delta t}{86400}\right)$$

### `temp_index` (Degree-Day)
Melt potential $M_{\text{pot}}$ ($\text{mm}$) is proportional to temperature above freezing:

$$M_{\text{pot}} = \max\left(0, C_{\text{melt}} \cdot (T - T_{\text{thresh}}) \cdot \frac{\Delta t}{86400}\right)$$

Where $C_{\text{melt}}$ is `snow_melt_factor_mm_c_d` (default $3.5\ \text{mm}/(^\circ\text{C}\cdot\text{day})$).

### `temp_index_rad` (Temperature + Net Radiation Index)
Combines degree-day melt with incoming shortwave solar radiation $R_s$ ($\text{W}/\text{m}^2$):

$$M_{\text{pot}} = \max\left(0, \left[C_{\text{melt}} (T - T_{\text{thresh}}) + C_{\text{rad}} (1 - \alpha_{\text{snow}}) R_s\right] \cdot \frac{\Delta t}{86400}\right)$$

### `energy_balance_2layer`
Solves a bulk snowpack energy balance accounting for net shortwave and Brutsaert longwave radiation, bulk aerodynamic sensible and latent heat fluxes (with vapor-gradient dry sublimation), internal cold-content deficit before melt onset, liquid water retention capacity (5% of $\text{SWE}$), and cold-content-conserving refreezing.

---

## 4. Evapotranspiration (`et`)

### Potential Evapotranspiration (PET)

#### `penman_monteith` (FAO-56 Standard)
Uses air temperature, solar radiation, wind speed $u_2$, and vapor pressure $e_a$:

$$\text{PET} = \frac{0.408 \Delta (R_n - G) + \gamma \frac{900}{T + 273} u_2 (e_s - e_a)}{\Delta + \gamma (1 + 0.34 u_2)}$$

#### `priestley_taylor`
Radiation-driven equilibrium evaporation:

$$\text{PET} = \alpha_{\text{PT}} \cdot \frac{\Delta}{\Delta + \gamma} \cdot \frac{R_n}{\lambda}, \quad \alpha_{\text{PT}} = 1.26$$

#### `hargreaves`
Temperature-based method requiring daily temperature extremes ($T_{\text{max}}, T_{\text{min}}$):

$$\text{PET} = 0.0023 \cdot R_a \cdot (T_{\text{mean}} + 17.8) \cdot \sqrt{T_{\text{max}} - T_{\text{min}}}$$

#### `passthrough`
Directly consumes forcing input `forcing.pet_mm` without recalculation.

### Actual Evapotranspiration (AET) Partitioning

Computed PET is extracted in three stages using Beer-Lambert vegetation cover $f_{\text{veg}} = 1 - \exp(-k_{\text{ext}} \cdot \text{LAI}_m)$:

1. **Canopy Evaporation**: Free water on wet foliage evaporates at potential rate:
   $$E_{\text{canopy}} = \min(S_{\text{canopy}}, \text{PET})$$
   $$\text{PET}_{\text{rem}} = \text{PET} - E_{\text{canopy}}$$

2. **Bare Soil Evaporation**: Extracted from the top soil layer (Layer 0) over the non-vegetated fraction $(1 - f_{\text{veg}})$:
   $$E_{\text{soil}} = \min\left((\theta_0 - \theta_{\text{res}, 0}) \Delta z_0,\ \text{PET}_{\text{rem}} \cdot (1 - f_{\text{veg}}) \cdot \beta_{\text{soil}, 0}\right)$$

3. **Transpiration**: Extracted across soil layers over the vegetated fraction $f_{\text{veg}}$ weighted by normalized root distribution fractions $\hat{f}_{\text{root}, i}$ and soil moisture stress $\beta_i$ (or Feddes $\alpha(h)$ when `feddes_reduction_flag = true`):
   $$T_i = \min\left((\theta_i - \theta_{\text{wp}, i}) \Delta z_i,\ \text{PET}_{\text{rem}} \cdot f_{\text{veg}} \cdot \hat{f}_{\text{root}, i} \cdot \beta_i\right)$$

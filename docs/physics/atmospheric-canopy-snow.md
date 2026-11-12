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
The canopy acts as a linear interception reservoir scaled by monthly Leaf Area Index $\text{LAI}_m$:

$$C_{\text{eff}} = S_{\text{canopy,max}} \cdot \frac{\text{LAI}_m}{3.0}$$

If rainfall $P_{\text{rain}}$ exceeds available canopy capacity $C_{\text{eff}} - S_{\text{canopy}}$:

$$\begin{aligned}
\Delta S &= \min(P_{\text{rain}}, C_{\text{eff}} - S_{\text{canopy}}) \\
S_{\text{canopy}, t+\Delta t} &= S_{\text{canopy}, t} + \Delta S \\
P_{\text{throughfall}} &= P_{\text{rain}} - \Delta S
\end{aligned}$$

### `rutter`
A physical fraction $p_{\text{direct}} = \exp(-0.5 \cdot \text{LAI}_m)$ passes directly through the canopy gaps as direct throughfall. The remainder $(1 - p_{\text{direct}}) P_{\text{rain}}$ enters canopy storage. When storage exceeds capacity $C_{\text{eff}}$, exponential drainage occurs:

$$D_{\text{drain}} = K_{\text{drain}} \cdot \exp\left(b_{\text{drain}} \cdot (S_{\text{canopy}} - C_{\text{eff}})\right) \cdot \Delta t$$

Total throughfall reaching the ground is:

$$P_{\text{throughfall}} = p_{\text{direct}} \cdot P_{\text{rain}} + D_{\text{drain}}$$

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
Solves a two-layer energy balance accounting for surface net radiation, sensible heat flux, latent heat flux, ground heat flux, internal cold content deficit, liquid water retention capacity (up to 5% of $\text{SWE}$), and nocturnal refreezing.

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

Computed PET is extracted in three hierarchical stages:

1. **Canopy Evaporation**: Free water on wet foliage evaporates at potential rate:
   $$E_{\text{canopy}} = \min(S_{\text{canopy}}, \text{PET})$$
   $$\text{PET}_{\text{rem}} = \text{PET} - E_{\text{canopy}}$$

2. **Transpiration**: Extracted from soil layers according to root distribution fractions $f_{\text{root}, i}$ and soil moisture stress $\beta_i$:
   $$\beta_i = \operatorname{clamp}\left(\frac{\theta_i - \theta_{\text{wp}, i}}{\theta_{\text{fc}, i} - \theta_{\text{wp}, i}}, 0, 1\right)$$
   $$T_i = \text{PET}_{\text{rem}} \cdot f_{\text{root}, i} \cdot \beta_i$$

3. **Bare Soil Evaporation**: Extracted strictly from the top soil layer (Layer 0):
   $$E_{\text{soil}} = \text{PET}_{\text{rem}} \cdot (1 - f_{\text{veg}}) \cdot \beta_0$$

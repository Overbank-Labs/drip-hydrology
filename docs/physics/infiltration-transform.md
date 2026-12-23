# Infiltration & Runoff Transformation

This page details the formulations that partition surface liquid input (rainfall throughfall + snowmelt) into soil infiltration vs. fast surface runoff, and the overland hydrograph transformation methods.

---

## Direct Impervious Area & Profile Deficit

Before applying infiltration equations, `drip` splits liquid input $W_{\text{in}}$ across directly connected impervious surfaces:

$$\begin{aligned}
Q_{\text{imp}} &= W_{\text{in}} \cdot f_{\text{imp}} \\
W_{\text{perv}} &= W_{\text{in}} \cdot (1 - f_{\text{imp}})
\end{aligned}$$

The total soil profile moisture capacity and current deficit are defined over $N$ vertical soil layers:

$$W_{\text{porosity}} = \sum_{i=1}^N \phi_i \cdot \Delta z_i, \quad W_{\text{current}} = \sum_{i=1}^N \theta_i \cdot \Delta z_i, \quad D_{\text{storage}} = \max(0, W_{\text{porosity}} - W_{\text{current}})$$

---

## 1. Infiltration Formulations (`infiltration`)

### `vic_variable_infiltration` (Default)
Assumes sub-grid point infiltration capacities $i$ follow a statistical Pareto distribution parameterized by shape exponent $b$ (`vic_b_infilt`, typically $0.01 - 0.5$):

$$F(i) = 1 - \left(1 - \frac{i}{i_m}\right)^b, \quad i_m = (1 + b) \cdot W_{\text{porosity}}$$

Given current profile storage $W$, the effective threshold capacity $i_0$ is:

$$i_0 = i_m \cdot \left[1 - \left(1 - \frac{W}{W_{\text{porosity}}}\right)^{1 / (1 + b)}\right]$$

Surface runoff $Q_{\text{surf}}$ is integrated over the saturated fraction of the catchment:

$$Q_{\text{surf}} = \begin{cases}
W_{\text{perv}} - W_{\text{porosity}} + W + W_{\text{porosity}} \left(1 - \frac{i_0 + W_{\text{perv}}}{i_m}\right)^{1+b} & \text{if } i_0 + W_{\text{perv}} < i_m \\
W_{\text{perv}} - (W_{\text{porosity}} - W) & \text{if } i_0 + W_{\text{perv}} \ge i_m
\end{cases}$$

---

### `green_ampt`
Solves the implicit cumulative Green-Ampt infiltration equation via Newton-Raphson iterations to track wetting front progression $F(t)$:

$$F_{t+\Delta t} - F_t - \psi \Delta\theta \ln\left(\frac{F_{t+\Delta t} + \psi \Delta\theta}{F_t + \psi \Delta\theta}\right) = K_{\text{sat}} \Delta t$$

Where:
- $K_{\text{sat}}$: Saturated hydraulic conductivity (`green_ampt_ksat_mm_h`, $\text{mm}/\text{h}$).
- $\psi$: Wetting front suction head (`green_ampt_suction_mm`, $\text{mm}$).
- $\Delta \theta = \phi_0 - \theta_0$: Moisture deficit in the surface layer.
- $F$: Cumulative infiltrated water depth ($\text{mm}$), resetting after 24 consecutive dry hours.

If $W_{\text{perv}} > (F_{t+\Delta t} - F_t)$, excess water generates infiltration-excess (Hortonian) surface runoff.

---

### `curve_number` (Continuous SCS Runoff)
Continuously tracks cumulative event precipitation $P_{\text{cum}}$ and initial abstraction $I_a = 0.2 S$:

$$S = \frac{25400}{CN} - 254, \quad I_a = 0.2 S$$

$$P_e(t) = \begin{cases} \frac{(P_{\text{cum}} - I_a)^2}{P_{\text{cum}} - I_a + S} & \text{if } P_{\text{cum}} > I_a \\ 0 & \text{if } P_{\text{cum}} \le I_a \end{cases}$$

Incremental surface runoff during timestep $\Delta t$ is computed as:

$$Q_{\text{surf}} = P_e(t) - P_e(t - \Delta t)$$

---

### `swat_curve_number`
Dynamically derives dry ($CN_1$) and wet ($CN_3$) curve numbers from $CN_2$ (Neitsch et al., 2011) and interpolates retention $S(SW)$ between $S_1$ and $S_3$ using profile soil moisture between wilting point and saturation.

---

### `noah_mp_schaake`
Replicates the sub-grid runoff formulation from WRF-Hydro and Noah-MP (Schaake et al., 1996):

$$I_{\text{max}} = D_{\text{storage}} \cdot \left(1 - \exp\left[-refkdt \cdot \frac{K_{\text{sat}}}{K_{\text{ref}}} \cdot \frac{\Delta t}{86400}\right]\right)$$

$$Q_{\text{surf}} = \frac{W_{\text{perv}}^2}{W_{\text{perv}} + I_{\text{max}}}$$

Where $refkdt$ is the dimensionless infiltration scaling parameter (`noah_refkdt`, default $3.0$).

---

### `topmodel_saturation`
Computes saturation-excess runoff on the dynamically saturated contributing area fraction $A_c$:

$$A_c = \exp\left(-\frac{D_{\text{storage}}}{m}\right)$$

$$Q_{\text{sat}} = W_{\text{perv}} \cdot A_c$$

On the remaining unsaturated fraction $(1 - A_c)$, infiltration occurs up to $K_{\text{sat}} \cdot \Delta t$; any excess becomes Hortonian runoff $Q_{\text{unsat}}$.

---

### `hbv_beta`
Computes direct runoff fraction using the HBV-96 empirical power-law Beta routine normalized by field capacity $W_{\text{fc}}$:

$$Q_{\text{surf}} = W_{\text{perv}} \cdot \left(\min\left(1, \frac{W_{\text{current}}}{W_{\text{fc}}}\right)\right)^\beta$$

Where $\beta$ is `hbv_beta` (default $2.0$).

---

### `initial_constant`
Replicates the classic initial abstraction + constant loss rate model:
1. Satisfies initial loss $I_{\text{loss}}$ (`initial_loss_mm`).
2. Thereafter infiltrates at constant rate $f_c$ (`constant_loss_rate_mm_h`). Excess becomes surface runoff.

---

### `richards_1d_finite_vol`
Evaluates 1D finite-volume Darcy-Buckingham surface boundary infiltration into Layer 0 using geometric-mean conductivity $\sqrt{K_{\text{sat}} K(\theta_0)}$ and Brooks-Corey matric suction gradient $|\psi(\theta_0)| / (0.5 \Delta z_0) + 1$, coupled with sub-stepped vertical layer percolation.

---

## 2. Overland Runoff Hydrograph Transform (`transform`)

Once surface runoff excess $Q_{\text{surf}}$ is generated, it must travel across the subbasin hillslope before reaching the stream channel reach.

```mermaid
graph LR
    Q[Surface Runoff Excess mm] --> T{Transform Method}
    T -->|Passthrough| Reach[Immediate Channel Inflow]
    T -->|SCS UH| Queue1[Dimensionless Curvilinear UH Queue]
    T -->|Clark UH| Trans[Time-Area Translation] --> Res[Linear Storage Reservoir R]
    T -->|SWAT Surlag| Lag[Surface Lag Reservoir]
    Queue1 --> Reach
    Res --> Reach
    Lag --> Reach
```

### `passthrough` (Default)
Assumes instantaneous transfer from hillslope surface to the reach:

$$Q_{\text{reach}}(t) = Q_{\text{surf}}(t)$$

---

### `scs_unit_hydrograph`
Convolves surface runoff excess with the NRCS dimensionless unit hydrograph (PRF 484 curvilinear table).
Basin lag time $t_{\text{lag}}$ (`uh_lag_hours`) defines time to peak:

$$t_p = \frac{\Delta t}{2} + t_{\text{lag}}$$

Ordinates are sampled every $\Delta t$ and queued in `state.runoff_queue_mm`. Mass is strictly conserved ($\sum w_k = 1.0$).

---

### `clark_unit_hydrograph`
HEC-HMS Clark method combining:
1. **Time of Concentration ($T_c$)**: Translates runoff using the dimensionless time-area curve:
   $$A(t) = \begin{cases} 1.414 \left(\frac{t}{T_c}\right)^{1.5} & \text{if } t/T_c \le 0.5 \\ 1 - 1.414 \left(1 - \frac{t}{T_c}\right)^{1.5} & \text{if } t/T_c > 0.5 \end{cases}$$
2. **Linear Storage Attenuation ($R$)**:
   Routes translated runoff through a linear reservoir $S = R \cdot O$:
   $$C_a = \frac{\Delta t}{R + 0.5 \Delta t}, \quad O_t = C_a \cdot (S_t + I_t)$$

Parameters: `tc_hours` ($T_c$) and `clark_r_hours` ($R$).

---

### `swat_surface_lag`
SWAT exponential storage lag routing:

$$f_{\text{lag}} = 1 - \exp\left(-surlag \cdot \frac{\Delta t_{\text{hours}}}{T_c}\right)$$

$$Q_{\text{out}} = f_{\text{lag}} \cdot (S_{\text{overland}} + Q_{\text{surf}})$$

---

### `kinematic_wave` (Gridded Hillslope Sheet Flow)
Used in gridded modeling (`create_grid_model`) to simulate non-linear overland sheet flow across grid cells. Solves the continuity equation coupled with Manning's resistance equation:

$$\frac{\partial h}{\partial t} = -\frac{q_{\text{ov}}}{L}, \quad q_{\text{ov}} = \frac{\sqrt{S_0}}{n_{\text{ov}}} h^{5/3}$$

Where:
- $h$: Surface ponding depth on the grid cell ($\text{mm}$).
- $S_0$: Ground surface slope (`slope`, $\text{m}/\text{m}$).
- $n_{\text{ov}}$: Overland Manning roughness (`overland_manning_n`, $\text{s}/\text{m}^{1/3}$).
- $L$: Flow path length across the grid cell (`flow_length_m`, $\text{m}$).

Given available ponded water $h_{\text{avail}} = S_{\text{overland}}^{(t-1)} + Q_{\text{surf}} + Q_{\text{runon}}$, the implicit backward-Euler discretization is solved via Newton-Raphson iterations:

$$h^{(t)} + \left(\frac{\Delta t \sqrt{S_0}}{100 \cdot L \cdot n_{\text{ov}}}\right) \cdot \left(h^{(t)}\right)^{5/3} = h_{\text{avail}}$$

The routed overland outflow is:

$$Q_{\text{ov, out}} = h_{\text{avail}} - h^{(t)}$$

When a D8 flow direction grid (`flow_dir`) is provided, $Q_{\text{ov, out}}$ cascades to the downslope receiving cell as surface run-on $Q_{\text{runon}}$, allowing upslope runoff to re-infiltrate in downslope pervious cells before discharging to stream channels. Mass is conserved strictly to machine precision.

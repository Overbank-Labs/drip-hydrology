# River Network Routing & Reservoirs

This page documents the formulations that route channel streamflow through the river network DAG, inline level-pool reservoirs, and flood bypass diversions.

---

## 1. Reach Mass Balance & Continuity

At each timestep $\Delta t$, total inflow entering reach $k$ ($I_k$) combines upstream discharge from all incoming tributaries plus lateral runoff and interflow from connected HRUs:

$$I_k(t) = \sum_{j \in \text{Upstream}(k)} Q_{\text{out}, j}(t) + Q_{\text{lateral}, k}(t) + Q_{\text{gw\_exchange}, k}(t)$$

Storage in the channel segment updates according to continuity:

$$S_{k, t+\Delta t} = \max\left(0, S_{k, t} + \left[I_k(t) - Q_{\text{out}, k}(t) - Q_{\text{diverted}, k}(t)\right] \cdot \Delta t\right)$$

---

## 2. Channel Routing Formulations (`routing`)

### `muskingum_cunge` (Default)
A physically-based variable parameter routing method approximating the diffusion wave equation (Cunge, 1969). Celerity $c$ and attenuation are evaluated dynamically from channel geometry and reference discharge:

$$c = \frac{5}{3} \cdot v_{\text{ref}}, \quad K = \frac{\Delta x}{c}, \quad X = \frac{1}{2} \left(1 - \frac{Q_{\text{ref}}}{B \cdot S_0 \cdot c \cdot \Delta x}\right)$$

Routing coefficients $C_1, C_2, C_3$ are evaluated each timestep:

$$D = 2 K (1 - X) + \Delta t$$

$$C_1 = \frac{\Delta t - 2 K X}{D}, \quad C_2 = \frac{\Delta t + 2 K X}{D}, \quad C_3 = \frac{2 K (1 - X) - \Delta t}{D}$$

$$Q_{\text{out}}(t) = C_1 I(t) + C_2 I(t - \Delta t) + C_3 Q_{\text{out}}(t - \Delta t)$$

Where:
- $\Delta x$: Reach length (`length_m`).
- $B$: Channel bottom width (`bottom_width_m`).
- $S_0$: Bed longitudinal slope (`slope`).
- $n$: Manning's roughness coefficient (`manning_n`).

---

### `muskingum`
Classic hydrological storage routing with fixed parameters $K$ (`muskingum_k_hours`) and $X$ (`muskingum_x`, $0 \le X \le 0.5$):

$$S = K \left[X I + (1 - X) Q_{\text{out}}\right]$$

$$Q_{\text{out}}(t) = C_1 I(t) + C_2 I(t - \Delta t) + C_3 Q_{\text{out}}(t - \Delta t)$$

---

### `kinematic_wave`
Nonlinear storage routing where discharge is related to channel storage via Manning's equation ($Q = \alpha S^\beta$ with $\beta = 5/3$):

$$\alpha = \frac{1}{n} \cdot \sqrt{S_0} \cdot B^{-2/3} \cdot (\Delta x)^{-5/3}$$

$$Q_{\text{out}} = \min\left(\alpha \cdot S^{5/3}, \frac{S}{\Delta t}\right)$$

---

### `impulse_response` & `lumped_lag`
- **`impulse_response`**: Convolves past inflow history with user-specified unit hydrograph weights (`unit_hydrograph_weights`).
- **`lumped_lag`**: Shifts inflow time series back by integer lag timesteps (`lag_steps`):
  $$Q_{\text{out}}(t) = I(t - k_{\text{lag}})$$

---

## 3. Inline Level-Pool Reservoir Routing (`level_pool_reservoir`)

Simulates impoundments, lakes, detention basins, or flood-control dams situated along a reach.

```mermaid
graph LR
    Inflow[Channel Inflow I_t] --> Lake[Reservoir Pool Storage S_t<br/>Surface Area A_res]
    Lake --> Orifice[Low-Flow Bottom Orifice Q_orif]
    Lake --> Weir[Emergency Spillway Weir Q_weir]
    Orifice --> Outflow[Downstream Outflow Q_out]
    Weir --> Outflow
```

### Analytical Hydraulics (Weir + Orifice)

When pool elevation $h = z_{\text{bed}} + S / A_{\text{res}}$ rises:

1. **Broad-Crested Spillway Weir**: Active when $h > z_{\text{weir}}$ (`weir_crest_elev_m`):
   $$Q_{\text{weir}} = C_{\text{weir}} \cdot L_{\text{weir}} \cdot (h - z_{\text{weir}})^{1.5}$$

2. **Low-Flow Outlet Orifice**: Active when $h > z_{\text{orifice}}$ (`orifice_center_elev_m`):
   $$Q_{\text{orifice}} = C_{\text{orifice}} \cdot A_{\text{orifice}} \cdot \sqrt{2 g (h - z_{\text{orifice}})}$$

Total reservoir outflow is $Q_{\text{out}} = Q_{\text{weir}} + Q_{\text{orifice}}$, constrained so that released volume cannot exceed available stored volume.

### Modified Puls Table Lookup

If `reservoir_storage_table_m3` and `reservoir_outflow_table_m3_s` are supplied, `drip` performs piecewise linear interpolation directly from the elevation-storage-outflow rating curve.

---

## 4. Flow Diversions

Reaches can divert water to an alternate reach (e.g. side-channel diversion, canal) or out of the watershed model:

$$\begin{aligned}
Q_{\text{excess}} &= \max\left(0, Q_{\text{out}} - Q_{\text{threshold}}\right) \\
Q_{\text{diverted}} &= \min\left(Q_{\text{max}}, f_{\text{div}} \cdot Q_{\text{excess}}\right) \\
Q_{\text{net}} &= Q_{\text{out}} - Q_{\text{diverted}}
\end{aligned}$$

- `diversion_target_reach = Some(target_idx)`: Diverted volume enters reach `target_idx` as tributary inflow during the same timestep.
- `diversion_target_reach = None`: Diverted volume is permanently removed from the watershed (e.g., municipal water export).

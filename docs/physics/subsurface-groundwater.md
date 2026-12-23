# Subsurface, Groundwater & Darcy

This page details vertical unsaturated percolation through multi-layer soil profiles, vadose zone interflow, unconfined and karst groundwater aquifers, 2D lateral Darcy network fluxes, and stream-aquifer exchange.

---

## 1. Vadose Zone Vertical Percolation (`percolation`)

Infiltrated water cascades downward through multi-layer soil layers ($\Delta z_1, \Delta z_2, \dots, \Delta z_N$). Drainage from the lowest soil layer provides deep recharge into the groundwater aquifer.

### `brooks_corey` (Default)
Unsaturated hydraulic conductivity is evaluated using effective saturation $S_e$:

$$S_e = \operatorname{clamp}\left(\frac{\theta - \theta_r}{\phi - \theta_r}, 0, 1\right)$$

$$K(\theta) = K_{\text{sat}} \cdot S_e^{3 + 2 / \lambda}$$

Where:
- $\phi$: Saturated porosity (`soil_porosity`).
- $\theta_r$: Residual moisture (`soil_residual_moisture`).
- $\lambda$: Pore-size distribution index (`soil_brooks_corey_lambda`, default $0.25$).

Percolation flux out of layer $i$ is driven by gravity drainage:

$$q_{\text{perc}, i} = K(\theta_i) \cdot \Delta t$$

---

### `van_genuchten`
Uses the Mualem-van Genuchten hydraulic model ($m = 1 - 1/n$):

$$K(\theta) = K_{\text{sat}} \cdot S_e^{0.5} \cdot \left[1 - (1 - S_e^{1/m})^m\right]^2$$

Parameter: `soil_van_genuchten_n` (typically $1.3 - 2.5$). Nonlinear gravity drainage is sub-stepped at up to 1-hour internal increments for coarse daily timesteps.

---

### `linear_bucket`
Excess soil moisture above field capacity $\theta_{\text{fc}}$ drains as a linear reservoir:

$$q_{\text{perc}} = \max\left(0, (\theta - \theta_{\text{fc}}) \cdot \Delta z \cdot (1 - \exp(-k_{\text{drain}} \cdot \Delta t))\right)$$

---

### `swat_storage_routing`
SWAT travel-time storage routing across layer thickness:

$$TT = \frac{(\phi - \theta_{\text{fc}}) \cdot \Delta z}{K_{\text{sat}}}$$

$$q_{\text{perc}} = (\theta - \theta_{\text{fc}}) \cdot \Delta z \cdot \left(1 - \exp\left[-\frac{\Delta t}{TT}\right]\right)$$

---

## 2. Vadose Interflow / Baseflow (`baseflow`)

Lateral subsurface interflow drains perched water from intermediate soil layers or the bottom vadose zone directly into the local stream reach.

### `arno` (Default)
Two-regime nonlinear baseflow (Todini, 1996; Liang et al., 1994):

$$W_{\text{frac}} = \frac{W_{\text{bottom}}}{\phi_{\text{bottom}} \cdot \Delta z_{\text{bottom}}}$$

$$Q_{\text{interflow}} = \begin{cases}
\frac{D_1 \cdot D_3}{D_2} \cdot W_{\text{frac}} & \text{if } W_{\text{frac}} \le D_2 \\
D_1 \cdot D_3 + D_1 \cdot (1 - D_3) \cdot \left(\frac{W_{\text{frac}} - D_2}{1 - D_2}\right)^{D_4} & \text{if } W_{\text{frac}} > D_2
\end{cases}$$

Where:
- $D_1$: Maximum baseflow rate (`arno_d1`, $\text{mm}/\text{day}$).
- $D_2$: Threshold storage fraction (`arno_d2`, typically $0.5 - 0.9$).
- $D_3$: Linear baseflow fraction at threshold $D_2$ (`arno_d3`, default $0.2$).
- $D_4$: Nonlinear exponent (`arno_d4`, typically $1.5 - 4.0$).

---

### `topmodel`
Exponential drainage based on catchment average saturation deficit $\bar{S}$:

$$Q_{\text{interflow}} = Q_0 \cdot \exp\left(-\frac{\bar{S}}{m}\right) \cdot \Delta t$$

---

### `linear_reservoir` & `power_law`
Linear or nonlinear drainage of drainable vadose water:

$$Q_{\text{interflow}} = k_{\text{interflow}} \cdot W_{\text{drainable}}^p \cdot \Delta t$$

---

## 3. Groundwater Aquifers (`groundwater`)

Aquifers receive deep vertical percolation from the overlying HRUs and supply sustained baseflow to stream channels.

```mermaid
graph TD
    Recharge[Deep Vertical Percolation] --> GW{Aquifer Formulation}
    GW -->|Linear Reservoir| S1[S_aq: Linear Recession k_base]
    GW -->|Unconfined Table| S2[Dynamic Water Table Head h_aq<br/>Specific Yield Sy + Capillary Rise]
    GW -->|Karst Dual-Porosity| S3[Conduit Storage S_c + Matrix Storage S_m<br/>Bidirectional Exchange K_ex]
    S1 --> Baseflow[Baseflow to Channel Reach]
    S2 --> Baseflow
    S3 --> Baseflow
```

### `unconfined_water_table` (Default)
Tracks physical groundwater table elevation $h_{\text{aq}}$ ($\text{m}$) and drainable storage $S_{\text{gw}}$ ($\text{mm}$):

$$S_{\text{gw}} = (h_{\text{aq}} - z_{\text{bedrock}}) \cdot S_y \cdot 1000$$

$$\Delta h = \frac{R_{\text{deep}} - Q_{\text{baseflow}}}{1000 \cdot S_y}$$

Where $S_y$ is specific yield (`specific_yield`, drainable porosity $\approx 0.10 - 0.25$).
Upward capillary rise flux replenishes root zone moisture when the water table is near the surface.

---

### `karst_dual_porosity`
Specifically engineered for carbonate karst terrains with sinkholes, losing streams, and conduit springs:

- **Matrix Storage ($S_m$)**: Microporous bedrock block storage ($70\%$ of diffuse recharge). Drains slowly via $K_m$ (`baseflow_k`).
- **Conduit Storage ($S_c$)**: Fast-flow karst solution cavities and caves ($30\%$ of recharge). Drains rapidly via $K_c$ (`karst_conduit_k`).
- **Bidirectional Matrix-Conduit Exchange**:
  $$q_{\text{ex}} = K_{\text{ex}} \cdot (S_m - S_c)$$
  Positive flux transfers matrix storage to conduits during recession; negative flux recharges matrix storage from pressurized conduits during storm pulses. Hydraulic head $h_{\text{aq}}$ updates dynamically with total drainable karst storage.

Total karst discharge to stream reaches is:

$$Q_{\text{karst}} = K_c \cdot S_c + K_m \cdot S_m$$

---

## 4. 2D Lateral Subsurface Darcy Network (`lateral_gw`)

When `lateral_gw = "darcy_network"`, groundwater cells exchange water laterally across connected boundaries using fixed interface transmissivity $T_{ij}$:

$$Q_{ij} = T_{ij} \cdot W_{ij} \cdot \left(\frac{h_i - h_j}{L_{ij}}\right) \cdot \Delta t$$

When `lateral_gw = "topographic_boussinesq"`, transmissivity varies dynamically with mean saturated thickness $b_k = \max(h_k - z_{\text{bed}, k}, 0)$ via the unconfined Dupuit-Boussinesq formulation:

$$T_{\text{eff}} = \frac{K_i + K_j}{2} \cdot \frac{b_i + b_j}{2}$$

- $T_{ij}$: Interface transmissivity ($\text{m}^2/\text{s}$).
- $W_{ij}$: Interface contact width ($\text{m}$).
- $L_{ij}$: Centroid-to-centroid distance ($\text{m}$).

Conservation is exact via proportional donor-capacity scaling across multi-edge star nodes.

---

## 5. Stream–Aquifer Coupling (`stream_aquifer`)

Couples channel water surface elevation $h_{\text{reach}}$ with the connected aquifer hydraulic head $h_{\text{aq}}$:

### `riverbed_conductance`
Bidirectional Darcy exchange through the streambed sediment layer:

$$Q_{\text{exchange}} = C_{\text{bed}} \cdot (h_{\text{aq}} - h_{\text{reach}})$$

- If $h_{\text{aq}} > h_{\text{reach}}$: Gaining stream (aquifer discharges into channel).
- If $h_{\text{reach}} > h_{\text{aq}}$: Losing stream (channel water infiltrates through bed sediment, recharging aquifer).

### `one_way_gaining`
Restricts transmission losses to zero:

$$Q_{\text{exchange}} = \max\left(0, C_{\text{bed}} \cdot (h_{\text{aq}} - h_{\text{reach}})\right)$$

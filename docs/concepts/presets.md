# Model Presets

`drip` includes six pre-configured presets replicating classic hydrological models from engineering and earth science literature. Each preset standardizes:
1. Physics options across all 12 stages.
2. Soil vertical layering (layer counts and thicknesses).
3. Parameter defaults and literature calibration bounds.
4. Default computational timestep ($\Delta t$).

You can instantiate any preset in Python with `drip.Model.from_preset("<preset_name>")` or in TOML via `preset = "<preset_name>"`.

---

## Preset Comparison Matrix

| Preset Key | Canonical Model | Primary Application | Default $\Delta t$ | Infiltration | Soil Layers | Routing |
|:---|:---|:---|:---:|:---|:---:|:---|
| **`hec_hms`** | USACE HEC-HMS | Event & Flood Hydrology | 3600 s (1 hr) | SCS Curve Number | 1 Layer (1.0 m) | Muskingum |
| **`vic`** | UW VIC-3L | Macroscale Land Surface | 86400 s (1 day) | VIC $b$-Curve | 3 Layers (0.1, 0.3, 1.5 m) | Muskingum-Cunge |
| **`wrf_hydro`** | NCAR WRF-Hydro / NWM | Coupled Land-Atmosphere | 3600 s (1 hr) | Noah-MP Schaake | 4 Layers (0.1, 0.3, 0.6, 1.0 m) | Muskingum-Cunge |
| **`swat`** | USDA SWAT | Agricultural Watersheds | 86400 s (1 day) | SWAT Variable CN | 4 Layers (0.05, 0.25, 0.7, 1.0 m) | Muskingum |
| **`topmodel`** | TOPMODEL (Beven & Kirkby) | Topographic Saturated Runoff | 86400 s (1 day) | Saturation-Excess Area | 2 Layers (0.2, 1.2 m) | Kinematic Wave |
| **`hbv`** | SMHI HBV-96 | Conceptual Catchment Runoff | 86400 s (1 day) | HBV $\beta$-Routine | 2 Layers (0.3, 1.0 m) | Impulse Response |
| **`wflow_sbm`** | Deltares Wflow.jl SBM | Distributed Land Hydrology | 86400 s (1 day) | SBM Hortonian & Saturation | 4 Layers (0.05, 0.05, 0.3, 0.8 m) | Kinematic Wave |

---

## 1. USACE HEC-HMS (`hec_hms`)

Replicates the standard loss, transform, and routing methods of the U.S. Army Corps of Engineers Hydrologic Engineering Center's Hydrologic Modeling System:

- **Canopy**: `bucket`
- **Rain/Snow Split**: `threshold` ($T_{\text{thresh}} = 0.5^\circ\text{C}$)
- **Infiltration / Loss**: `curve_number` (SCS Runoff Curve Number equation TR-55)
- **Direct Runoff Transform**: `scs_unit_hydrograph` (Dimensionless curvilinear hydrograph PRF 484)
- **Baseflow**: `linear_reservoir`
- **Channel Routing**: `muskingum` ($K, X$)
- **Default $\Delta t$**: 3600 seconds (1 hour)

### Standard Calibration Bounds
```python
{
    "scs_curve_number": (50.0, 95.0),
    "uh_lag_hours": (0.5, 10.0),
    "muskingum_k_hours": (0.5, 24.0),
    "muskingum_x": (0.05, 0.45),
}
```

---

## 2. University of Washington VIC-3L (`vic`)

Replicates the macroscale Variable Infiltration Capacity land surface model (Liang et al., 1994; Wood et al., 2002):

- **Canopy**: `bucket` (with monthly leaf area index LAI)
- **Rain/Snow Split**: `linear_ramp` (transition over $[-1.0^\circ\text{C}, +2.5^\circ\text{C}]$)
- **Snowpack**: `energy_balance_2layer` (albedo aging, cold content, liquid water refreezing)
- **Evapotranspiration**: `penman_monteith`
- **Infiltration**: `vic_variable_infiltration` (statistical sub-grid storage capacity $b$-curve)
- **Percolation**: `brooks_corey`
- **Baseflow**: `arno` (linear drainage below threshold $D_2$; rapid non-linear interflow $D_4$ above)
- **Groundwater**: `linear_reservoir`
- **Channel Routing**: `muskingum_cunge` (variable wave celerity and hydraulic diffusion)
- **Default $\Delta t$**: 86400 seconds (1 day)

### Standard Calibration Bounds
```python
{
    "vic_b_infilt": (0.01, 0.50),
    "arno_d1": (0.1, 30.0),
    "arno_d2": (0.1, 0.95),
    "arno_d4": (1.0, 4.0),
    "canopy_max_storage_mm": (0.5, 8.0),
}
```

---

## 3. NCAR WRF-Hydro / NOAA NWM (`wrf_hydro`)

Replicates the hydrological physics used in the National Water Model and coupled WRF-Hydro land-atmosphere simulations (Gochis et al., 2015):

- **Rain/Snow Split**: `wet_bulb` (psychrometric precipitation phase separation)
- **Canopy**: `rutter` (throughfall fraction + exponential drainage)
- **Snowpack**: `energy_balance_2layer`
- **Infiltration**: `noah_mp_schaake` (Schaake et al., 1996 sub-grid infiltration parameter $refkdt$)
- **Percolation**: `brooks_corey` across a 4-layer 2.0 m soil column
- **Baseflow / Interflow**: `power_law`
- **Overland Transform**: `clark_unit_hydrograph` ($T_c, R$)
- **Subsurface Lateral**: `darcy_network` (2D lateral Darcy flow across connected aquifer units)
- **Stream-Aquifer Exchange**: `riverbed_conductance` (bidirectional gaining and losing reaches)
- **Channel Routing**: `muskingum_cunge`
- **Default $\Delta t$**: 3600 seconds (1 hour)

### Standard Calibration Bounds
```python
{
    "noah_refkdt": (0.5, 8.0),
    "tc_hours": (0.5, 12.0),
    "manning_n": (0.02, 0.12),
    "baseflow_k": (0.001, 0.10),
}
```

---

## 4. USDA SWAT (`swat`)

Replicates the continuous catchment hydrology of the Soil and Water Assessment Tool (Arnold et al., 1998; Neitsch et al., 2011):

- **Rain/Snow Split**: `threshold`
- **Canopy**: `bucket`
- **Snowpack**: `temp_index`
- **Infiltration**: `swat_curve_number` (Curve number dynamically adjusted for profile soil moisture)
- **Percolation**: `swat_storage_routing` (excess water over field capacity travels vertically via travel time)
- **Overland Transform**: `swat_surface_lag` (surface runoff lag parameter $surlag$)
- **Baseflow**: `linear_reservoir`
- **Channel Routing**: `muskingum`
- **Default $\Delta t$**: 86400 seconds (1 day)

### Standard Calibration Bounds
```python
{
    "scs_curve_number": (55.0, 90.0),
    "swat_surlag": (0.5, 12.0),
    "baseflow_k": (0.005, 0.15),
    "linear_interflow_k": (0.005, 0.10),
}
```

---

## 5. Beven & Kirkby TOPMODEL (`topmodel`)

Replicates variable contributing area theory based on topographic index $\ln(a / \tan \beta)$ distributions (Beven & Kirkby, 1979):

- **Infiltration / Surface Runoff**: `topmodel_saturation` (water infiltrating saturated contributing area $A_c = \exp(-S_{\text{def}} / m)$ generates surface runoff instantly; unsaturated area infiltrates via $K_{\text{sat}}$)
- **Vadose Drainage**: `brooks_corey`
- **Baseflow**: `topmodel` (exponential subsurface recession $Q_b = Q_0 \exp(-\bar{S}/m)$)
- **Channel Routing**: `kinematic_wave`
- **Default $\Delta t$**: 86400 seconds (1 day)

### Standard Calibration Bounds
```python
{
    "topmodel_m": (0.005, 0.10),
    "topmodel_ln_te": (0.5, 6.0),
    "topmodel_ti_mean": (5.0, 15.0),
}
```

---

## 6. SMHI HBV-96 (`hbv`)

Replicates the Swedish Meteorological and Hydrological Institute's conceptual reservoir model (Bergström, 1976; Lindström et al., 1997):

- **Rain/Snow Split**: `threshold`
- **Snowpack**: `temp_index` ($melt = C_{\text{melt}} \cdot (T - T_{\text{thresh}})$)
- **Infiltration**: `hbv_beta` ($\Delta Q_{\text{direct}} = P \cdot (SM / FC)^\beta$)
- **Percolation**: `linear_bucket`
- **Baseflow & Interflow**: `power_law`
- **Channel Routing**: `impulse_response` (triangular weighting function)
- **Default $\Delta t$**: 86400 seconds (1 day)

### Standard Calibration Bounds
```python
{
    "hbv_beta": (1.0, 5.0),
    "snow_melt_factor_mm_c_d": (1.5, 6.0),
    "linear_interflow_k": (0.01, 0.20),
    "baseflow_k": (0.005, 0.08),
}
```

---

## 7. Deltares Wflow.jl SBM (`wflow_sbm` / `wflow`)

Replicates the Land Hydrology SBM model from Deltares Wflow.jl (Topog_SBM based; Vertessy and Elsenbeer, 1999; Gash, 1979; Feddes et al., 1978):

- **Canopy**: `gash` (Gash analytical model; sub-daily `modified_rutter`)
- **Rain/Snow Split**: `linear_ramp`
- **Snowpack & Glaciers**: `hbv_snow` (HBV-96 liquid/dry snow, $s_{\text{refreeze}}=0.05$, $s_{\text{whc}}=0.10$, HBV-light glacier build-up and degree-day melt)
- **Evapotranspiration**: `penman_monteith` with Feddes root water uptake reduction ($\alpha(h)$ with $h_1, h_2, h_3(T_p), h_4$)
- **Infiltration**: `wflow_sbm` (compacted/non-compacted areas + frozen soil capacity reduction factor $f_{\text{frozen}}$)
- **Percolation**: `wflow_sbm` (multi-layer Brooks-Corey unsaturated transfer + exponential/constant $K_{\text{sat}}(z)$ depth profiles)
- **Baseflow / Subsurface Lateral**: `wflow_sbm` (Topog_SBM lateral kinematic wave baseflow)
- **Groundwater**: `wflow_sbm` (saturated bucket tracking with water table depth, Zammouri/Wang capillary rise, and leakage)
- **Channel Routing**: `kinematic_wave`
- **Default $\Delta t$**: 86400 seconds (1 day)

### Standard Calibration Bounds
```python
{
    "f_kv_decay_m": (0.1, 5.0),
    "canopy_max_storage_mm": (0.5, 6.0),
    "snow_melt_factor_mm_c_d": (1.5, 6.0),
    "capillary_max_depth_m": (0.5, 5.0),
}
```

---

## Overriding Presets

You can easily select a preset as a baseline and override any specific stages in Python or TOML:

```python
import drip

# Start with VIC-3L, but substitute Karst dual-porosity groundwater
# and Muskingum-Cunge routing with riverbed conductance:
cfg = drip.ModelConfig.from_preset("vic")
cfg_dict = cfg.to_dict()
cfg_dict["groundwater"] = "karst_dual_porosity"
cfg_dict["stream_aquifer"] = "riverbed_conductance"

custom_cfg = drip.ModelConfig(**cfg_dict)
model = drip.Model(custom_cfg)
```

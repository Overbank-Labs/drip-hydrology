# Physics Pipeline & Compatibility

`drip` breaks the hydrological cycle down into twelve discrete physical stages. At each simulation timestep $\Delta t$, the engine advances these stages sequentially across all HRUs, Aquifers, and Reaches.

---

## The 12 Hydrological Stages

```mermaid
graph TD
    S1[1. Rain / Snow Partitioning] --> S2[2. Canopy Interception & Drainage]
    S2 --> S3[3. Snowpack Accumulation & Melt]
    S3 --> S4[4. Potential & Actual Evapotranspiration]
    S4 --> S5[5. Infiltration & Fast Runoff Partitioning]
    S5 --> S6[6. Overland Runoff Hydrograph Transformation]
    S5 --> S7[7. Multi-Layer Vadose Zone Percolation]
    S7 --> S8[8. Vadose Interflow / Baseflow]
    S7 --> S9[9. Groundwater Aquifer Column]
    S9 --> S10[10. 2D Lateral Subsurface Darcy Network]
    S9 <--> S11[11. Stream–Aquifer Exchange]
    S6 --> S12[12. Topological River Reach Routing]
    S8 --> S12
    S11 --> S12
```

| Order | Stage Key | Purpose | Available Formulations |
|:---:|:---|:---|:---|
| 1 | `rain_snow` | Partition precipitation into liquid rain and solid snow | `threshold`, `linear_ramp`, `wet_bulb` |
| 2 | `canopy` | Intercept rainfall in vegetation canopy; throughfall | `bucket`, `rutter`, `gash`, `modified_rutter` |
| 3 | `snow` | Snowpack aging, cold content, melt, refreezing, sublimation, glaciers | `temp_index`, `temp_index_rad`, `energy_balance_2layer`, `hbv_snow` |
| 4 | `et` | Potential & actual evapotranspiration across canopy/soil/transpiration | `penman_monteith`, `priestley_taylor`, `hargreaves`, `passthrough` |
| 5 | `infiltration` | Partition ground water into surface runoff vs soil infiltration | `vic_variable_infiltration`, `green_ampt`, `curve_number`, `initial_constant`, `richards_1d_finite_vol`, `noah_mp_schaake`, `swat_curve_number`, `topmodel_saturation`, `hbv_beta`, `wflow_sbm` |
| 6 | `transform` | Overland runoff delay & unit hydrograph/kinematic routing to reach | `passthrough`, `scs_unit_hydrograph`, `clark_unit_hydrograph`, `custom_unit_hydrograph`, `swat_surface_lag`, `kinematic_wave` |
| 7 | `percolation` | Vertical unsaturated soil moisture redistribution | `brooks_corey`, `van_genuchten`, `linear_bucket`, `swat_storage_routing`, `wflow_sbm` |
| 8 | `baseflow` | Vadose zone interflow & drainage to river channel | `arno`, `topmodel`, `linear_reservoir`, `power_law`, `wflow_sbm` |
| 9 | `groundwater` | Deep aquifer storage, water table head, and capillary rise | `passive`, `linear_reservoir`, `nonlinear_power_law`, `unconfined_water_table`, `karst_dual_porosity`, `wflow_sbm` |
| 10 | `lateral_gw` | 2D lateral Darcy / Dupuit-Boussinesq flow across connected aquifer cells | `isolated`, `darcy_network`, `topographic_boussinesq` |
| 11 | `stream_aquifer`| Dynamic riverbed exchange between channel and water table | `one_way_gaining`, `riverbed_conductance` |
| 12 | `routing` | River network routing through DAG and inline reservoirs | `muskingum_cunge`, `impulse_response`, `kinematic_wave`, `lumped_lag`, `muskingum`, `level_pool_reservoir` |

---

## Mass Conservation Invariants

Regardless of the selected formulation combinations, `drip` enforces three conservation laws:

1. **Infiltration Partitioning**:
   $$\text{Runoff}_{\text{surface}} + \text{Infiltration} = \text{Liquid Input}$$
   Any water exceeding soil profile porosity ($\sum \phi_i \cdot \Delta z_i$) is rejected and converted into saturation-excess surface runoff.

2. **Overland Transformation**:
   Overland routing methods (`scs_unit_hydrograph`, `clark_unit_hydrograph`, `swat_surface_lag`) conserve mass by holding deferred runoff in internal queues (`runoff_queue_mm` or `overland_storage_mm`). Total integrated transformed runoff equals total excess input.

3. **Stream Reach Routing Continuity**:
   $$S_{t+\Delta t} = S_t + (Q_{\text{in}} - Q_{\text{out}} - Q_{\text{div}}) \cdot \Delta t$$
   Reaches cannot release more water than is available in current channel storage plus inflow volume.

---

## Querying Catalog Metadata

To discover all valid options, default bounds, and stage descriptions programmatically:

=== "Python"
    ```python
    import json
    import drip

    catalog = json.loads(drip.schema())
    for stage in catalog["physics_stages"]:
        print(f"Stage: {stage['stage']}")
        print(f"  Options: {stage['options']}")
        print(f"  Default: {stage['default_option']}")
    ```

=== "Bash / CLI"
    ```bash
    drip --schema
    ```

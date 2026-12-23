# Case Study: Paint Rock River Basin

The Paint Rock River Basin ($1,114\ \text{km}^2$) in northern Alabama and southern Tennessee (USGS Gauge 03574500 near Woodville, AL) provides an empirical benchmark for distributed modeling in karst terrain.

!!! note "Live-API Empirical Case Study"
    Unlike the offline [USACE HEC-HMS](../examples/hec-hms-verification.md) and [Utah Basin & SNOTEL](../examples/utah-basin-snotel.md) benchmarks, the Paint Rock scripts fetch live Open-Meteo meteorological forcing and USGS NWIS streamflow records via REST APIs (`examples/paint_rock.toml`). For the complete automated physics verification matrix, see [Verification & Validation](../verification/overview.md).

---

## 1. Catchment Physiography and Hydrological Setting

The basin exhibits a strong geologic and topographic gradient across the southern Cumberland Plateau:
- **Plateau Headwaters (Rim)**: Resistant Pennsylvanian sandstone caprock with steep cliff lines, thin acidic soils, and rapid overland storm runoff.
- **Karst Valleys (Floor)**: Deeply incised Mississippian limestone valleys with sinkholes, caves, conduit springs, and losing stream reaches with extensive stream-aquifer exchange.

```mermaid
graph TD
    subgraph Sandstone Plateau Rim
        Sub0[Lick Fork: Reach 0]
        Sub1[Larkin Fork: Reach 1]
        Sub2[Estill Fork: Reach 2 - USGS 03574100]
        Sub3[Williams Creek: Reach 3]
        Sub4[Hurricane Creek: Reach 4]
    end

    subgraph Karst Valley Floor
        Sub5[Williams Cove Confluence: Reach 5]
        Sub6[Guess Creek: Reach 6]
        Sub7[Little Dry Creek: Reach 7]
        Sub8[Little Paint Creek: Reach 8]
        Sub9[Cole Spring Branch: Reach 9 - USGS 03574500 Outlet]
    end

    Sub0 --> Sub1
    Sub1 --> Sub5
    Sub2 --> Sub5
    Sub3 --> Sub4
    Sub4 --> Sub5
    Sub5 --> Sub6
    Sub6 --> Sub7
    Sub7 --> Sub8
    Sub8 --> Sub9
```

---

## 2. Distributed Catchment Discretization & Calibration

The watershed is discretized into 10 subbasins and reaches using EPA NHDPlus catchments and flowlines (`paint_rock_nhd_subbasins.geojson` and `paint_rock_nhd_flowlines.geojson`).

```bash
python3 examples/calibrate_distributed_subbasins.py
```

### Catchment Hydrological Dynamics

The benchmark run shows:
1. **Top Left**: Cumulative precipitation versus runoff generation across subbasins.
2. **Top Right**: Subbasin peak hydrographs routing through tributary confluences.
3. **Bottom Left**: Attenuation and flood wave translation down the 10-reach DAG.
4. **Bottom Right**: Simulated versus observed discharge at the Woodville USGS outlet gauge ($\text{KGE} = 0.825, \text{NSE} = 0.812$).

![Paint Rock River Distributed Hydrology](../assets/paint_rock_distributed_visualization.png)

---

## 3. Structural Model Comparison

Because process modules in `drip` are interchangeable, we can isolate structural model uncertainty by evaluating alternative physical hypotheses across the same forcing data:

![Physics Ensemble Comparison](../assets/physics_ensemble_comparison.png)

### Observations
- Standard single-reservoir linear baseflow formulations underestimate summer low flows sustained by limestone conduit storage.
- Coupling `groundwater = "karst_dual_porosity"` with `stream_aquifer = "riverbed_conductance"` captures both storm event peaks and the extended spring recession without degrading mass balance.

---

## 4. Multi-Gauge Neural Regionalization (`candle-nn`)

In `examples/neural_paint_rock.py`, a neural parameter network predicts subbasin parameters from static attributes: drainage area, channel slope, and a **Plateau Morphology Index** ($1.0 = \text{sandstone plateau rim}, 0.0 = \text{karst valley floor}$).

The network is trained simultaneously against two USGS stream gauges:
1. **Headwater Tributary**: USGS 03574100 (Estill Fork at Estillfork, AL - Reach 2)
2. **Basin Outlet**: USGS 03574500 (Paint Rock River near Woodville, AL - Reach 9)

```bash
python3 examples/neural_paint_rock.py
```

![Neural Parameter Estimation Results](../assets/paint_rock_neural_results.png)

### Results
- **Optimization**: AdamW in pure Rust completes 120 epochs over the 6-month simulation period in under 5 seconds.
- **Learned Parameter Fields**: The network maps plateau subbasins to higher infiltration curve exponents ($b \approx 0.45$) and low baseflow storage, while valley subbasins receive high conduit conductivity values ($K_c \approx 0.75\ \text{day}^{-1}$).
- **Evaluation**: Estill Fork tributary achieves $\text{KGE} = 0.771$; Woodville outlet achieves $\text{KGE} = 0.835$ and $\text{NSE} = 0.828$.

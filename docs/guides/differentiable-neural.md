# Differentiable Hydrology & Neural Regionalization

Calibrating distributed hydrological models across ungauged basins often runs into equifinality and spatial discontinuities. Tuning independent parameter sets for dozens of subbasins with derivative-free search (like DDS or SCE-UA) either overfits gauged sub-catchments or requires ad-hoc spatial smoothing.

`drip` tackles regionalization through a differentiable hydrological backend built with HuggingFace's [`candle`](https://github.com/huggingface/candle) tensor framework in Rust. Rather than calibrating static subbasin parameters individually, a neural network learns a mapping from static physical attributes (e.g., drainage area, channel slope, terrain morphology) directly to bounded hydrological parameters across the catchment network. The entire model (neural network + hydrological physics + channel network routing) is trained end-to-end via gradient descent.

---

## 1. Differentiable Architecture

```mermaid
graph TD
    subgraph Input Attributes [Catchment Geomorphic Features]
        Attrs["Attribute Matrix [N_subbasins, In_Features]<br/>Area, Slope, Elevation, Terrain Morphology"]
    end

    subgraph Neural Parameter Estimator [Rust Candle-NN]
        Net["ParameterNet (Multi-Layer Perceptron)<br/>Linear -> GELU -> Linear -> Sigmoid -> Physical Bounding"]
    end

    subgraph Differentiable Physics Core [DiffDripModel]
        Params["Physical Parameter Tensors [N_subbasins, N_params]<br/>Canopy Cap, VIC b, Infiltration, Conduit K, Matrix K..."]
        Forcings["Forcing Tensors [T, N_subbasins]<br/>Precipitation, Temperature"]
        Forward["Forward Differentiable Pipeline<br/>Smooth Canopy -> Smooth Snow -> Smooth Infil -> Network DAG"]
        SimQ["Simulated Discharge Tensor [T, N_reaches]"]
    end

    subgraph Loss & Multi-Gauge Autograd [AdamW in Rust]
        Obs["Streamflow Observations at Target Gauges<br/>Tributary Gauge & Outlet Gauge"]
        Loss["Multi-Gauge Loss: Sum(w_i * (1 - KGE_i))"]
    end

    Attrs --> Net
    Net --> Params
    Params --> Forward
    Forcings --> Forward
    Forward --> SimQ
    SimQ --> Loss
    Obs --> Loss
    Loss -.->|Autograd Backward Tape| Net
```

---

## 2. Smooth Surrogate Operators for Discontinuous Hydrology

Standard hydrological equations contain non-differentiable step functions and hard min/max caps—such as freezing thresholds, canopy storage overflow, and surface ponding. These operations create zero or undefined gradients in standard automatic differentiation.

In `crates/drip-hydrology/src/diff/smooth.rs`, `drip` replaces these discontinuities with smooth surrogate operators with sharpness parameter $\beta$:

### Smooth Gate (Heaviside Surrogate)
Replaces temperature thresholds for precipitation phase partitioning and melt activation:

$$\sigma_\beta(x - x_0) = \frac{1}{1 + \exp(-\beta (x - x_0))}$$

### Smooth Extrema (`softplus` & `softmin`)
Approximates $\max(0, x)$ and $\min(a, b)$ while preserving non-zero gradients everywhere:

$$\operatorname{softplus}_\beta(x) = \frac{1}{\beta} \ln(1 + \exp(\beta x))$$

$$\operatorname{softmin}_\beta(a, b) = -\frac{1}{\beta} \ln\left(\exp(-\beta a) + \exp(-\beta b)\right)$$

### Smooth Bucket Step (`smooth_bucket_step`)
Evaluates canopy storage accumulation and throughfall drainage smoothly:

$$S_{\text{new}} = \operatorname{softmin}(S_{\text{prev}} + P, S_{\text{cap}}), \quad \text{Spill} = \operatorname{softplus}(S_{\text{prev}} + P - S_{\text{cap}})$$

---

## 3. End-to-End Training with `NeuralTrainer`

`drip.NeuralTrainer` executes the forward pass, autograd tape, and AdamW updates entirely in Rust, releasing the Python GIL.

### Example: Multi-Gauge Training

```python
import numpy as np
import drip

# 1. Subbasin static attribute matrix: [10 subbasins, 3 features]
# Features: [Area_km2 / 100, Slope * 100, Plateau_Morphology_Index]
attributes = np.array([
    [0.56, 0.79, 1.0], # Steep sandstone plateau rim
    [1.04, 0.49, 0.9],
    [1.66, 0.35, 0.8],
    # ...
    [1.33, 0.08, 0.0], # Alluvial karst valley floor
], dtype=np.float32)

# 2. Parameter bounding envelopes:
# [canopy_max_storage_mm, infil_param, perc_rate, baseflow_rate, gw_k_matrix, gw_k_conduit, karst_exchange_k, routing_k]
# (also inspectable programmatically via trainer.parameter_names)
bounds_min = [1.5, 0.10, 0.30, 0.50, 0.02, 0.35, 0.10, 0.0005]
bounds_max = [4.0, 0.60, 2.50, 0.95, 0.10, 0.85, 0.40, 0.0080]

# 3. Instantiate trainer
trainer = drip.NeuralTrainer(
    subbasin_areas_m2=areas_m2,
    subbasin_to_reach=subbasin_to_reach,
    downstream_reaches=downstreams,
    in_features=3,
    bounds_min=bounds_min,
    bounds_max=bounds_max,
    reach_lengths_m=reach_lengths_m,
    reach_slopes=reach_slopes,
    dt_seconds=86400.0,
    config=drip.ModelConfig(
        canopy="bucket",
        snow="temp_index",
        et="penman_monteith",
        infiltration="vic_variable_infiltration",
        groundwater="karst_dual_porosity",
        routing="muskingum_cunge",
    ),
)

# 4. Train with AdamW across headwater and outlet gauges simultaneously
loss_history = trainer.train(
    attributes=attributes,
    precip_mm=precip_2d,           # [T, N_subbasins]
    temp_c=temp_2d,               # [T, N_subbasins]
    gauge_indices=[2, 9],         # Estill Fork (Reach 2) & Woodville Outlet (Reach 9)
    gauge_observations=[obs_trib, obs_outlet],
    gauge_weights=[0.5, 0.5],     # Equal weight on headwater and outlet dynamics
    epochs=120,
    lr=0.04,
)

# 5. Extract predicted parameter distributions
predicted_params = trainer.predict_parameters(attributes)
# Returns [N_subbasins, N_params] bounded within bounds_min and bounds_max
```

### Why This Approach Works
1. **Physical Parameter Bounds**: Sigmoid activation outputs are scaled into physically realistic ranges (e.g., canopy storage between 1.5 and 4.0 mm).
2. **Spatial Regularization**: Ungauged subbasins inherit parameters based on their physical similarity to gauged areas, eliminating arbitrary manual regionalization schemes.
3. **Multi-Gauge Loss Formulation**: Calibrating simultaneously against headwater tributaries and downstream mainstems prevents the model from achieving a good outlet fit through compensating errors in upstream reaches.

# Model Calibration & Diagnostics

Parameter calibration using Dynamically Dimensioned Search (DDS), goodness-of-fit evaluation with hydrological signatures, automated error diagnosis, and synthetic design storms.

---

## 1. Dynamically Dimensioned Search (DDS)

Calibration is performed with **Dynamically Dimensioned Search** (Tolson & Shoemaker, 2007), an optimization algorithm specifically developed for high-dimensional, computationally intensive hydrological models.

### Algorithm Highlights
- **Global-to-Local Transition**: In early iterations, DDS perturbs almost all parameters simultaneously to explore parameter space globally.
- **Dynamic Coordinate Reduction**: As iterations proceed ($k \to k_{\text{max}}$), the probability $P(k)$ of perturbing each coordinate decreases logarithmically:
  $$P(k) = 1 - \frac{\ln(k)}{\ln(k_{\text{max}})}$$
  In late stages, DDS perturbs only 1–2 parameters at a time, performing efficient fine-tuning without getting trapped in local minima.
- **Reflection Boundaries**: Candidate parameters sampled outside physical bounds $[\theta_{\text{min}}, \theta_{\text{max}}]$ are reflected back into the feasible space.

### Python Usage

```python
import drip
from drip.calibration import calibrate

# Model instance
model = drip.Model.from_preset("vic")

# Define target parameter bounds (supports @zone masks and __scale spatial multipliers)
bounds = {
    "vic_b_infilt": (0.02, 0.60),
    "canopy_max_storage_mm": (1.0, 8.0),
    "arno_d1": (0.5, 30.0),
    "arno_d2": (0.2, 0.9),
    "baseflow_k": (0.005, 0.10),
}

# Calibrate against single gauge or multi-gauge dict {reach_idx: (obs_array, weight)}
best_params, diag_summary = calibrate(
    model=model,
    precip_mm=precip_series,
    temp_c=temp_series,
    observed_flow=observed_streamflow_m3_s,
    parameter_bounds=bounds,
    max_evals=200,
    metric="kge", # "kge" | "nse" | "pearson_r"
    seed=42,
    reach_idx=None, # Or pass observed_flow={0: (obs0, 0.5), 1: (obs1, 0.5)}
    workers=4,      # Evaluates batches in parallel via native Rust model.run_batch()
    num_threads=None, # Optional explicit thread budget (default: DRIP_NUM_THREADS / auto)
)

print("Optimized Parameters:", best_params)
print("Final KGE Score:", diag_summary["best_score"])
```

---

## 2. Hydrological Signatures & Metrics

`drip.ai.calculate_signatures(simulated, observed)` evaluates classic statistical and hydrological benchmarks:

### Kling-Gupta Efficiency (KGE)
Decomposes hydrograph error into correlation, variability, and volume bias components (Gupta et al., 2009; Kling et al., 2012):

$$\text{KGE} = 1 - \sqrt{(r - 1)^2 + (\alpha - 1)^2 + (\beta - 1)^2}$$

Where:
- $r$: Pearson product-moment correlation coefficient.
- $\alpha = \sigma_{\text{sim}} / \sigma_{\text{obs}}$: Relative variability ratio (peakiness vs. damping).
- $\beta = \mu_{\text{sim}} / \mu_{\text{obs}}$: Relative bias ratio (total water balance error).

### Nash-Sutcliffe Efficiency (NSE)
$$\text{NSE} = 1 - \frac{\sum (Q_{\text{obs}} - Q_{\text{sim}})^2}{\sum (Q_{\text{obs}} - \bar{Q}_{\text{obs}})^2}$$

### Percent Bias (PBIAS)
$$\text{PBIAS} = 100 \cdot \frac{\sum (Q_{\text{sim}} - Q_{\text{obs}})}{\sum Q_{\text{obs}}}$$

```python
from drip.metrics import calculate_signatures

sigs = calculate_signatures(sim_q, obs_q)
print(f"KGE: {sigs['kge']:.3f}")
print(f"NSE: {sigs['nse']:.3f}")
print(f"Pearson r: {sigs['pearson_r']:.3f}")
print(f"Variability (alpha): {sigs['alpha_variability']:.2f}")
print(f"Volume Bias (PBIAS): {sigs['pbias_percent']:.1f}%")
```

---

## 3. Automated Hydrograph Diagnostics

The `drip.ai.diagnose` function automatically inspects simulation signatures, identifies hydrological error patterns, and produces actionable debugging hints:

```python
from drip.metrics import diagnose

eval_results = diagnose(simulated=sim_q, observed=obs_q)

for note in eval_results["diagnostic_notes"]:
    print("•", note)
```

**Diagnostic Rule Examples:**
- $\text{PBIAS} > +15\%$: *Model overpredicts total runoff volume (+22.4%). Increase PET demand or canopy interception.*
- $\text{PBIAS} < -15\%$: *Model underpredicts total volume (-18.2%). Decrease PET or increase infiltration capacity.*
- $\alpha > 1.25$: *Hydrograph is overly peaky/flashy ($\alpha=1.42$). Increase baseflow retention or routing lag.*
- $\alpha < 0.80$: *Hydrograph is excessively damped ($\alpha=0.68$). Consider increasing infiltration-excess runoff.*

---

## 4. Synthetic Design Storms (`drip.design_storm`)

For event-based flood forecasting, culvert sizing, or dam safety simulations, generate synthetic design rainfall hyetographs:

```python
import numpy as np
import drip

# Generate 24-hour SCS Type II design storm with 85 mm total depth (1-hour dt)
hyetograph_mm = drip.design_storm(
    total_depth_mm=85.0,
    duration_hours=24.0,
    dt_seconds=3600.0,
    storm_type="scs_type_ii",
)

print(f"Generated {len(hyetograph_mm)} timesteps.")
print(f"Peak rainfall intensity: {np.max(hyetograph_mm):.2f} mm/h")
```

### Supported Storm Distributions
- **`scs_type_i`**: Pacific maritime climate (wet winters, dry summers).
- **`scs_type_ia`**: Pacific Northwest coastal climate.
- **`scs_type_ii`**: Most of the United States (intense mid-duration thunderstorm bursts).
- **`scs_type_iii`**: Gulf of Mexico and Atlantic coastal areas with heavy tropical precipitation.
- **`alternating_block`**: Standard flood-frequency IDF hyetograph where peak precipitation blocks alternate symmetrically around the storm midpoint.

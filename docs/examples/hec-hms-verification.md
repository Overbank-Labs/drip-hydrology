# USACE HEC-HMS Verification Benchmark

To verify numerical implementation against established engineering standards, both the automated CI suite (`tests/test_hms_verification.py`) and the benchmark script (`examples/verify_hms_replication.py`) compare `drip` directly against governing equations from the **U.S. Army Corps of Engineers HEC-HMS Technical Reference Manual (CPD-74B)** and **USACE Engineering Manual EM 1110-2-1417**.

---

## 1. SCS Curve Number Infiltration Loss

Evaluates the NRCS/SCS continuous retention equation (TR-55 / HEC-HMS TRM Ch. 4):

$$S = \frac{25400}{CN} - 254, \quad I_a = 0.2 S, \quad P_e = \frac{(P - I_a)^2}{P - I_a + S}$$

Evaluated across Curve Numbers $CN \in [60, 65, 75, 85, 95]$ and rainfall depths $P \in [0, 120\ \text{mm}]$:

- **Maximum Absolute Discrepancy**: `0.00e+00 mm` (CI asserts `atol = 1e-10`)
- **Correlation**: $R^2 = 1.000000$
- **Result**: **Exact Mathematical Identity**

---

## 2. Initial & Constant Loss Rate

Evaluates cumulative initial abstraction $I_a$ satisfaction followed by constant infiltration capacity $f_c$ (`tests/test_hms_verification.py`):

- **Evaluated Sequence**: Multi-hour variable hyetograph with $I_a = 12.0\ \text{mm}$, $f_c = 3.5\ \text{mm/h}$, $\Delta t = 1.0\ \text{h}$
- **Maximum Absolute Discrepancy**: `< 1.0 × 10⁻¹⁰ mm`
- **Result**: **Exact Mathematical Identity**

---

## 3. Muskingum Channel Reach Routing

Evaluates channel storage routing under the USACE EM 1110-2-1417 benchmark equation:

$$Q_{t} = C_1 I_t + C_2 I_{t-1} + C_3 Q_{t-1}$$

$$C_1 = \frac{\Delta t - 2 K X}{2 K (1 - X) + \Delta t}, \quad C_2 = \frac{\Delta t + 2 K X}{2 K (1 - X) + \Delta t}, \quad C_3 = \frac{2 K (1 - X) - \Delta t}{2 K (1 - X) + \Delta t}$$

Benchmarked with a 120 m³/s flood wave through a channel reach with $K = 12.0\ \text{h}$, $X = 0.20$, and $\Delta t = 1.0\ \text{h}$:

- **Maximum Absolute Discrepancy**: `2.21e-08 m³/s`
- **Peak Arrival Time**: Identical timestep
- **Correlation**: $R^2 = 1.000000$

---

## 4. Clark & SCS 484 Unit Hydrograph Transforms

### Clark (1945) Unit Hydrograph
Evaluates the HEC-HMS dimensionless time-area translation curve followed by linear reservoir attenuation:

$$A(t) = \begin{cases} 1.414 \left(\frac{t}{T_c}\right)^{1.5} & \text{if } t/T_c \le 0.5 \\ 1 - 1.414 \left(1 - \frac{t}{T_c}\right)^{1.5} & \text{if } t/T_c > 0.5 \end{cases}, \qquad O_t = \frac{\Delta t}{R + 0.5 \Delta t} \cdot (S_t + I_t)$$

Benchmarked with $T_c = 3.5\ \text{h}$, $R = 2.5\ \text{h}$, and $50.0\ \text{mm}$ runoff excess impulse:

- **Maximum Absolute Discrepancy**: `1.78e-15 mm` (**Machine Epsilon**)

### SCS 484 Dimensionless Unit Hydrograph
Evaluates the 33-ordinate NRCS/HEC-HMS dimensionless unit hydrograph (`tests/test_hms_verification.py`, $t_{\text{lag}} = 2.5\ \text{h}$, $40.0\ \text{mm}$ excess):

- **Maximum Absolute Discrepancy**: `< 1.0 × 10⁻¹² mm` (**Exact Identity**)

---

## 5. End-to-End 48-Hour Catchment Flood Simulation

A complete watershed simulation combining SCS Type II rainfall, SCS Curve Number loss, SCS 484 Unit Hydrograph transform, and Muskingum reach routing:

- **Catchment Area**: $75.0\ \text{km}^2$
- **Design Storm**: 24-hour SCS Type II distribution with $85.0\ \text{mm}$ total rainfall depth
- **Basin Parameters**: $CN = 78.0$, SCS UH basin lag $t_{\text{lag}} = 3.0\ \text{h}$, Muskingum $K = 5.0\ \text{h}$, $X = 0.20$

```bash
# Run automated CI verification tests
.venv/bin/pytest tests/test_hms_verification.py -v

# Regenerate end-to-end comparison figure
.venv/bin/python examples/verify_hms_replication.py
```

![USACE HEC-HMS Verification Benchmark](../assets/hms_replication_comparison.png)

### Verified Performance Metrics
- **Peak Discharge**: HEC-HMS Theoretical = `64.34 m³/s` | `drip` Replicated = `64.37 m³/s` (`+0.05%`)
- **Pearson Correlation ($r$)**: `0.999998`
- **Nash-Sutcliffe Efficiency (NSE)**: `0.999995`
- **Kling-Gupta Efficiency (KGE)**: `0.999292`
- **Cumulative Domain Water Balance Error**: `1.87 × 10⁻⁷ m³`

For analytical verification of non-HEC-HMS physics (FAO-56 Penman-Monteith, Green-Ampt, VIC, SWAT, Snow Energy Balance, Van Genuchten, Dupuit-Forchheimer Darcy, Kinematic Wave, Muskingum-Cunge, and Level-Pool Reservoir hydraulics), see the [Verification & Validation Matrix](../verification/overview.md).

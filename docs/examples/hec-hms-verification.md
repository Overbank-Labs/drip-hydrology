# USACE HEC-HMS Verification Benchmark

To verify numerical implementation against established standards, `examples/verify_hms_replication.py` compares `drip` directly against governing equations from the **U.S. Army Corps of Engineers HEC-HMS Technical Reference Manual (CPD-74B)** and **USACE Engineering Manual EM 1110-2-1417**.

---

## 1. SCS Curve Number Infiltration Loss

Evaluates the NRCS/SCS continuous retention equation (TR-55):

$$S = \frac{25400}{CN} - 254, \quad I_a = 0.2 S, \quad P_e = \frac{(P - I_a)^2}{P - I_a + S}$$

Evaluated across Curve Numbers $CN \in [65, 75, 85]$ and rainfall depths $P \in [0, 100\ \text{mm}]$:
- **Maximum Absolute Discrepancy**: $< 10^{-14}\ \text{mm}$
- **Correlation**: $R^2 = 1.000000$
- **Result**: **Exact Mathematical Identity (Machine Precision)**

---

## 2. Muskingum Channel Reach Routing

Evaluates channel storage routing under the USACE EM 1110-2-1417 benchmark equation:

$$Q_{t} = C_1 I_t + C_2 I_{t-1} + C_3 Q_{t-1}$$

$$C_1 = \frac{\Delta t - 2 K X}{2 K (1 - X) + \Delta t}, \quad C_2 = \frac{\Delta t + 2 K X}{2 K (1 - X) + \Delta t}, \quad C_3 = \frac{2 K (1 - X) - \Delta t}{2 K (1 - X) + \Delta t}$$

Benchmarked with a 120 $\text{m}^3/\text{s}$ flood hydrograph wave through a channel reach with $K = 12.0\ \text{hours}$, $X = 0.20$, and $\Delta t = 1.0\ \text{hour}$:
- **Maximum Absolute Discrepancy**: $< 10^{-14}\ \text{m}^3/\text{s}$
- **Correlation**: $R^2 = 1.000000$
- **Result**: **Exact Identity**

---

## 3. Clark Unit Hydrograph Transform

Evaluates the HEC-HMS Clark (1945) dimensionless time-area translation curve followed by linear storage reservoir routing:

$$A(t) = \begin{cases} 1.414 \left(\frac{t}{T_c}\right)^{1.5} & \text{if } t/T_c \le 0.5 \\ 1 - 1.414 \left(1 - \frac{t}{T_c}\right)^{1.5} & \text{if } t/T_c > 0.5 \end{cases}$$

$$O_t = \frac{\Delta t}{R + 0.5 \Delta t} \cdot (S_t + I_t)$$

Benchmarked with $T_c = 3.5\ \text{hours}$, $R = 2.5\ \text{hours}$, and $50.0\ \text{mm}$ runoff excess impulse:
- **Maximum Absolute Discrepancy**: $< 10^{-14}\ \text{mm}$
- **Result**: **Exact Identity**

---

## 4. End-to-End 48-Hour Catchment Flood Simulation

A complete watershed simulation benchmark:
- **Catchment Area**: $75.0\ \text{km}^2$
- **Design Storm**: 24-hour SCS Type II distribution with $85.0\ \text{mm}$ total rainfall depth
- **Basin Parameters**: $CN = 78.0$, SCS Unit Hydrograph basin lag $t_{\text{lag}} = 3.0\ \text{hours}$, Channel Muskingum $K = 5.0\ \text{hours}$, $X = 0.20$

```bash
python3 examples/verify_hms_replication.py
```

![USACE HEC-HMS Verification Benchmark](../assets/hms_replication_comparison.png)

### Performance Metrics:
- **Peak Discharge**: HEC-HMS Theoretical = $111.45\ \text{m}^3/\text{s}$ | `drip` Replicated = $111.45\ \text{m}^3/\text{s}$ ($0.00\%$ discrepancy)
- **Pearson Correlation ($r$)**: $0.999998$
- **Nash-Sutcliffe Efficiency (NSE)**: $0.999997$
- **Kling-Gupta Efficiency (KGE)**: $0.999996$
- **Cumulative Domain Water Balance Error**: $< 1.0 \times 10^{-14}\ \text{m}^3$

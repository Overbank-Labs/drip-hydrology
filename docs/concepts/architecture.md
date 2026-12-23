# Architecture & Domain Coupling

`drip` represents a watershed as a coupled hydrologic system composed of three spatial primitives:

1. **Hydrologic Response Units (HRUs)**: 1D vertical columns simulating canopy interception, snowpack dynamics, evapotranspiration, infiltration, unsaturated soil moisture percolation, and interflow.
2. **Aquifers**: Subsurface storage reservoirs tracking dynamic groundwater table elevation, deep recharge, rapid conduit vs. slow matrix flow (in karst systems), capillary rise, and 2D lateral Darcy flux across adjacent cells.
3. **Reaches**: River channel segments connected in a Directed Acyclic Graph (DAG) that route water downstream using hydrodynamic or hydrological routing, coupled to aquifers and reservoirs.

---

## Domain Entity Relationships

```mermaid
classDiagram
    class DripModel {
        +ModelConfig config
        +Vec~HruParams~ hrus_params
        +Vec~HruState~ hrus_state
        +Vec~AquiferParams~ aquifer_params
        +Vec~AquiferState~ aquifer_state
        +Vec~LateralConnection~ lateral_connections
        +Vec~ReachParams~ reach_params
        +Vec~ReachState~ reach_state
        +ReachNetwork network
        +step(forcings) StepOutput
        +run(time_forcings) SimulationOutput
    }

    class HRU {
        +area_m2
        +canopy_storage_mm
        +swe_mm
        +soil_moisture_fraction[]
        +overland_storage_mm
        +runoff_queue_mm[]
    }

    class Aquifer {
        +area_m2
        +head_m
        +storage_mm
        +deep_storage_mm
        +specific_yield
    }

    class Reach {
        +length_m
        +slope
        +manning_n
        +storage_m3
        +outflow_m3_s
        +inflow_history_m3_s[]
    }

    class ReachNetwork {
        +downstream: Option~usize~[]
        +level_sets: usize[][]
        +hru_to_reach: (usize, f64)[]
        +diversion_targets: Option~usize~[]
    }

    DripModel *-- HRU
    DripModel *-- Aquifer
    DripModel *-- Reach
    DripModel *-- ReachNetwork
    HRU ..> Reach : Lateral Runoff & Interflow
    HRU ..> Aquifer : Deep Recharge
    Aquifer <..> Reach : Stream-Aquifer Exchange
    Aquifer <..> Aquifer : 2D Lateral Darcy
```

---

## 1. Topological River Network (DAG) & Level Sets

River networks in `drip` are structured as Directed Acyclic Graphs (DAGs). Each reach points to at most one `downstream` reach index, or `None` if it is a watershed terminal outlet.

### Level-Set Parallel Execution

To ensure correct hydrodynamic routing order, `drip` automatically sorts reaches into **topological level sets** using Kahn's algorithm:

1. **Level 0 (Headwaters)**: Reaches with zero upstream tributaries ($d_{\text{in}} = 0$). These execute first and in parallel.
2. **Level 1..K (Mid-basin reaches)**: Reaches that only depend on already-computed reaches from lower levels.
3. **Level Outlet**: The final terminal reach whose outflow represents total watershed discharge.

```mermaid
graph TD
    subgraph Level 0: Headwaters
        R0[Reach 0: Lick Fork]
        R1[Reach 1: Larkin Fork]
        R2[Reach 2: Estill Fork]
        R3[Reach 3: Williams Creek]
    end

    subgraph Level 1: Tributary Confluences
        R4[Reach 4: Hurricane Creek]
        R5[Reach 5: Williams Cove Confluence]
    end

    subgraph Level 2: Main Stem
        R6[Reach 6: Guess Creek]
    end

    subgraph Level 3: Lower Main Stem
        R7[Reach 7: Little Dry Creek]
    end

    subgraph Level 4: Basin Outlet
        R8[Reach 8: Little Paint Creek]
        R9[Reach 9: Woodville Outlet]
    end

    R0 --> R1
    R1 --> R5
    R2 --> R5
    R3 --> R4
    R4 --> R5
    R5 --> R6
    R6 --> R7
    R7 --> R8
    R8 --> R9
```

---

## 2. Stream–Aquifer Coupling & Flow Diversions

### Bi-directional Stream-Aquifer Exchange

When an aquifer is connected to a reach (`reach_params.connected_aquifer_idx = Some(aq_idx)`), water exchanges across the riverbed according to Darcy's law:

$$q_{\text{exchange}} = C_{\text{bed}} \cdot (h_{\text{aq}} - h_{\text{reach}})$$

- If $h_{\text{aq}} > h_{\text{reach}}$: The reach is **gaining** (aquifer discharges into the stream).
- If $h_{\text{reach}} > h_{\text{aq}}$: The reach is **losing** (stream infiltrates through the bed into the unconfined water table).
- For `stream_aquifer = "one_way_gaining"`, losing flux is constrained to zero (preventing bed transmission losses in humid headwaters).

### Channel Diversions

Reaches can simulate irrigation canals, flood bypass channels, and trans-basin diversions via four parameters:
- `diversion_target_reach`: Destination reach index (or `None` to divert water out of the watershed model domain).
- `diversion_threshold_m3_s`: Streamflow threshold $Q_{\text{thresh}}$ above which diversion begins.
- `diversion_fraction`: Proportion $f_{\text{div}} \in [0, 1]$ of flow above threshold diverted.
- `diversion_max_m3_s`: Maximum diversion capacity limit.

$$\begin{aligned}
Q_{\text{excess}} &= \max(0, Q_{\text{out}} - Q_{\text{thresh}}) \\
Q_{\text{div}} &= \min(Q_{\text{max}}, f_{\text{div}} \cdot Q_{\text{excess}}) \\
Q_{\text{net}} &= Q_{\text{out}} - Q_{\text{div}}
\end{aligned}$$

---

## 3. Lateral Subsurface 2D Darcy Network

For connected groundwater cells, `drip` computes lateral Darcy fluxes between centroids:

$$Q_{\text{lateral}} = T_{ij} \cdot W_{ij} \cdot \left(\frac{h_i - h_j}{L_{ij}}\right)$$

Where:
- $T_{ij}$: Transmissivity across the interface ($\text{m}^2/\text{s}$).
- $W_{ij}$: Interface width ($\text{m}$).
- $L_{ij}$: Centroid-to-centroid distance ($\text{m}$).
- $h_i, h_j$: Hydraulic head in adjacent cells ($\text{m}$).

---

## 4. Multi-Core & Distributed Cluster Execution

`drip` supports three composable levels of parallelism with bit-for-bit deterministic results across thread counts:

1. **Intra-Model Multi-Core Parallelism (Rayon)**: Within each timestep, `DripModel::step` automatically parallelizes independent HRU columns, D8 overland topological level-set waves (`overland_level_sets`), aquifer columns, 2D lateral Darcy edges, and river reach DAG level sets (`level_sets`) across CPU cores whenever work size exceeds synchronization thresholds. Per-step scratch buffers are reused across timesteps, and `return_grids=False` skips per-HRU output vector allocations.
2. **Multi-Core Ensemble & Calibration Batches (`model.run_batch`)**: Executes parameter sweeps or DDS calibration batches in parallel inside Rust with a single GIL release, sharing zero-copy read-only forcing arrays across threads and automatically sizing inner vs. outer parallelism to prevent oversubscription.
3. **Distributed Cluster Scaling (`pickle` + Thread Budgets)**: Both `Model` and `ModelConfig` implement the Python `pickle` protocol (preserving grids, masks, topological level sets, and initial-state snapshots), enabling direct distribution across Dask, Ray, PySpark, SLURM, and `multiprocessing` (`spawn`) workers. Control thread counts per process or per call via `DRIP_NUM_THREADS` / `RAYON_NUM_THREADS`, `drip.set_num_threads(n)`, or `model.run(..., num_threads=n)`.

---

## 5. Machine-Precision Mass Balance Audit

`drip` performs continuous mass accounting every timestep across the entire domain. Total storage is defined as:

$$S_{\text{total}} = \sum_{\text{HRUs}} (S_{\text{canopy}} + S_{\text{snow}} + S_{\text{soil}} + S_{\text{overland}}) + \sum_{\text{Aquifers}} S_{\text{aq}} + \sum_{\text{Reaches}} S_{\text{reach}}$$

The mass balance residual $\epsilon_{\text{bal}}$ is computed as:

$$\epsilon_{\text{bal}} = \left| \Delta S - (V_{\text{precip}} - V_{\text{et}} - V_{\text{outlet}}) \right|$$

In automated unit tests and continuous integration, $\epsilon_{\text{bal}}$ is verified to be within machine precision ($\approx 10^{-12}$ to $10^{-8}\ \text{m}^3$), confirming that no water is created or destroyed regardless of formulation choices.

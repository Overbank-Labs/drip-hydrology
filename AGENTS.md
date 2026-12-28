# AGENTS.md

Context and operational guidelines for agents working on `drip-hydrology`.

---

## 0. Session Memory & Required Tracking (`.agents/mem/`)

Always read and maintain the persistent memory files in `.agents/mem/` across coding sessions:
- **`.agents/mem/plan.md`**: High-level roadmap, completed milestones, and active/upcoming goals.
- **`.agents/mem/change_log.md`**: Detailed ledger of structural changes, feature additions, and bug fixes.
- **`.agents/mem/decisions.md`**: Key architectural, physics, and engineering decisions with their rationale.

### Mandatory Agent Tracking Rules:
1. **Track Changes & Bug Fixes**: Whenever you make a code change, add a feature, or fix a bug, **record it in `.agents/mem/change_log.md`** with a clear explanation of what changed. Update `.agents/mem/plan.md` if project milestones advance or priorities change.
2. **Document Decisions with Justifications**: Whenever you make a design decision, select an algorithm or dependency, adopt a modeling assumption, or pivot an implementation, **record it in `.agents/mem/decisions.md` with the explicit reason why the decision was made**.

---

## 1. Toolchain & Environment Quirks

- **Python Interpreter & Virtualenv**: Python 3.11 in `.venv/`. System Python (3.14 on macOS) will fail PyO3 build with version compatibility errors.
  - Always set `PYO3_PYTHON` when invoking Cargo commands:
    ```bash
    PYO3_PYTHON=$(pwd)/.venv/bin/python cargo test
    ```
- **Rebuilding Python Bindings (Maturin)**:
  - Run whenever modifying Rust code in `crates/drip-py` or `crates/drip-hydrology`:
    ```bash
    PYO3_PYTHON=$(pwd)/.venv/bin/python .venv/bin/maturin develop
    ```
- **Package Management**: Managed via `uv`. Use `.venv/bin/python` or `uv pip install <package>` (`.venv/bin/pip` binary is omitted).

---

## 2. Testing & Verification

- **Python Tests**:
  ```bash
  .venv/bin/pytest
  .venv/bin/pytest tests/test_grid_model.py -k test_grid_multi_reach_routing
  ```
- **Rust Unit & Integration Tests**:
  ```bash
  PYO3_PYTHON=$(pwd)/.venv/bin/python cargo test
  PYO3_PYTHON=$(pwd)/.venv/bin/python cargo test -p drip-hydrology test_infiltration_mass_conservation
  PYO3_PYTHON=$(pwd)/.venv/bin/python cargo test --test basin_simulation
  ```
- **Declarative Pipeline Verification**:
  ```bash
  .venv/bin/drip-run examples/paint_rock.toml
  .venv/bin/drip-run examples/utah_basin_vic_1km.toml
  ```

---

## 3. Monorepo Architecture & Entrypoints

- `crates/drip-hydrology`: Core simulation engine in Rust (`drip-hydrology` crate on `crates.io`).
  - `src/physics/`: Modular process formulations (`canopy`, `snow`, `et`, `infiltration`, `percolation`, `baseflow`, `groundwater`, `routing`, `transform`).
  - `src/diff/`: Differentiable Candle autograd engine and `DiffTrainer` for neural parameter estimation.
  - `src/network.rs`: Topological DAG routing, overland routing, level-set generation.
  - `src/engine.rs`: `DripModel` stepping, multi-reach routing loop, and strict mass balance tracking ($\Delta S = P - \text{ET} - Q_{\text{out}} \pm \epsilon$).
- `crates/drip-py`: PyO3 C-extension (`drip._drip`). Exposes `Model`, `ModelConfig`, `NeuralTrainer`, `schema()`.
- `python/drip/`:
  - `__init__.py`: Factory functions `create_distributed_model()` and `create_grid_model()`.
  - `config.py`: Declarative config loaders (`build_from_config`, `run_from_config`), CLI (`drip` / `drip-run`), REST API integrations (USGS NWIS, Open-Meteo, EPA NHDPlus, GridMET NetCDF).
  - `ai.py`: DDS calibration (`drip.ai.calibrate`), hydrograph diagnostics (`drip.ai.diagnose`), and KGE/NSE/PBIAS metrics.
  - `mcp.py`: Stdio JSON-RPC MCP server (`drip-mcp`) exposing model simulation, workflows, and schema inspection.

---

## 4. Modeling Gotchas & Conventions

- **Input Float Precision**: Rust PyO3 bindings expect `np.float64`. Cast all NetCDF or synthetic arrays with `np.asarray(..., dtype=np.float64)` before passing to `model.run()` or `model.step()`.
- **Fast Gridded Calibration Mode**:
  - Full gridded simulations allocate seven 3D `[T, ny, nx]` arrays (`et_mm`, `swe_mm`, `soil_moisture`, etc.).
  - During DDS calibration or high-iteration loops, pass `return_grids=False` to `model.run()`:
    ```python
    out = model.run(precip, temp, return_grids=False)
    ```
    This emits only `reach_streamflow_m3_s` and basin averages, reducing runtime to ~10–15 ms/step on large 1 km grids.
- **Meteorological Forcing Lapse Rates**:
  - GridMET and PRISM data already include high-resolution topographic elevation lapse adjustments.
  - Do **not** apply manual $-6.2^\circ\text{C/km}$ temperature lapse rates on top of GridMET, or mountain snowmelt will lag observed runoff by 50+ days.
- **Physical Diversions & Managed Systems**:
  - Gauges with upstream diversions (e.g., powerplant flumes, irrigation canals) must have `diversion_threshold_m3_s`, `diversion_fraction`, and `diversion_max_m3_s` parameterized in the reach network; otherwise natural flow simulations will overestimate low flows and skew variability ($\alpha$).
  - Rivers receiving transbasin imports (e.g., Strawberry Valley Project / CUP on Spanish Fork) carry artificial summer plateau flows (~8–11 m³/s in July–August) that local rainfall-runoff models will not generate unless injected.
- **Mass Balance Audit**:
  - Every step verifies strict continuity:
    $$\Delta S = P - \text{ET} - Q_{\text{out}} \pm \epsilon$$
  - Unit tests assert $\epsilon < 10^{-4}\text{ m}^3$. If changing any physics module, preserve exact mass balance conservation.

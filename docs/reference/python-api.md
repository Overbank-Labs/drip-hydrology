# Python API Reference

This reference documents the top-level Python classes and functions in the `drip` package.

---

## Model & Configuration

### `drip.ModelConfig`
Configuration class defining the physics formulations for all 12 stages.

```python
class ModelConfig:
    def __init__(
        self,
        rain_snow: str = "threshold",
        canopy: str = "bucket",
        snow: str = "temp_index",
        et: str = "penman_monteith",
        infiltration: str = "vic_variable_infiltration",
        percolation: str = "brooks_corey",
        baseflow: str = "arno",
        transform: str = "passthrough",
        groundwater: str = "unconfined_water_table",
        lateral_gw: str = "isolated",
        stream_aquifer: str = "one_way_gaining",
        routing: str = "muskingum_cunge",
        dt_seconds: float = 86400.0,
    ) -> None: ...

    @staticmethod
    def from_preset(preset: str) -> ModelConfig:
        """Create config from a canonical preset ('hec_hms', 'vic', 'wrf_hydro', 'swat', 'topmodel', 'hbv')."""
        ...

    def to_dict(self) -> dict[str, Any]:
        """Convert configuration to a Python dictionary."""
        ...
```

---

### `drip.Model`
The core hydrological simulation model instance.

```python
class Model:
    def __init__(self, config: ModelConfig | None = None) -> None:
        """Create a single-catchment lumped model with default parameters."""
        ...

    @staticmethod
    def from_preset(preset: str) -> Model:
        """Create a lumped model initialized with literature-standard parameters for a preset."""
        ...

    @staticmethod
    def distributed(
        config: ModelConfig,
        subbasin_areas_m2: list[float],
        subbasin_to_reach: list[int],
        downstream_reaches: list[int | None],
        reach_lengths_m: list[float] | None = None,
        reach_widths_m: list[float] | None = None,
        reach_slopes: list[float] | None = None,
        lateral_connections: list[tuple[int, int, float, float, float]] | None = None,
        routing_overrides: list[str | None] | None = None,
        diversion_targets: list[int | None] | None = None,
        diversion_thresholds: list[float] | None = None,
        diversion_fractions: list[float] | None = None,
    ) -> Model:
        """Construct a multi-subbasin distributed model connected by a river network DAG."""
        ...

    def step(
        self,
        precip_mm: float,
        temp_c: float,
        solar_rad: float = 200.0,
        vapor_press: float = 1.2,
        wind_speed: float = 2.0,
        pet: float | None = None,
        month: int | None = None,
    ) -> dict[str, Any]:
        """Advance the model by a single timestep dt_seconds."""
        ...

    def run(
        self,
        precip_mm: np.ndarray,
        temp_c: np.ndarray,
        solar_rad: np.ndarray | None = None,
        vapor_press: np.ndarray | None = None,
        wind_speed: np.ndarray | None = None,
        pet: np.ndarray | None = None,
        months: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Run full simulation over 1D NumPy forcing arrays, releasing the Python GIL."""
        ...

    def set_param(self, name: str, val: float) -> None:
        """Set a model parameter by name (supports indexed names, e.g. 'vic_b_infilt_2')."""
        ...

    def set_params(self, params: dict[str, float]) -> None:
        """Set multiple parameters from a dictionary."""
        ...

    def get_params(self) -> dict[str, float]:
        """Return dictionary of current parameter values."""
        ...

    def reset(self) -> None:
        """Reset all internal state variables (soil moisture, snow, reach storage) to initial defaults."""
        ...

    def state_json(self) -> str:
        """Serialize complete model states and parameters to a JSON string."""
        ...

    def set_state_json(self, json_str: str) -> None:
        """Restore complete model state from a JSON string."""
        ...
```

#### Return Dictionary from `model.run(...)`
- **`streamflow_m3_s`**: 1D NumPy array $[T]$ containing outlet discharge ($\text{m}^3/\text{s}$).
- **`reach_streamflow_m3_s`**: 2D NumPy array $[T, N_{\text{reaches}}]$ containing streamflow for every reach.
- **`mean_swe_mm`**: 1D NumPy array $[T]$ of domain-mean snow water equivalent ($\text{mm}$).
- **`mean_soil_moisture`**: 1D NumPy array $[T]$ of domain-mean volumetric soil moisture fraction.
- **`cumulative_balance_error_m3`**: Total cumulative domain water balance error across all timesteps ($\text{m}^3$).

---

## Distributed Model Helpers

### `drip.create_distributed_model`
High-level factory function constructing a distributed model from dictionaries describing subbasins, reaches, and land cover tiles.

::: drip.create_distributed_model

### `drip.create_grid_model`
High-level factory function constructing a 2D raster grid model with native `[T, y, x]` inputs and outputs, kinematic wave overland routing across D8 directions, and optional 2D Darcy groundwater flow.

::: drip.create_grid_model

### `drip.apply_land_cover`
Applies land-cover parameter profiles (`canopy_max_storage_mm`, `vic_b_infilt`, `scs_curve_number`, `impervious_fraction`, `overland_manning_n`, `monthly_lai`, `monthly_albedo`) in-place across active grid cells from a 2D land-cover array.

::: drip.apply_land_cover

### `drip.land_cover_profiles`
Returns physical parameter profiles and monthly LAI/albedo cycles for canonical land cover classes (`forest`, `grassland`, `cropland`, `urban`, `bare_soil`, `wetland`).

::: drip.land_cover_profiles

### `drip.presets`
Returns catalog of pre-configured presets, default timesteps, and calibration bounds.

::: drip.presets

### `drip.design_storm`
Generates synthetic design storm rainfall hyetographs (`scs_type_i`, `scs_type_ia`, `scs_type_ii`, `scs_type_iii`, `alternating_block`).

::: drip.design_storm

---

## Configuration & Pipeline Runner

### `drip.build_from_config`
Builds and parameterizes a `Model` instance from a TOML or JSON file or dictionary.

::: drip.config.build_from_config

### `drip.run_from_config`
Executes an end-to-end simulation or calibration workflow defined in a config file.

::: drip.config.run_from_config

### `drip.load_config`
Parses a TOML or JSON file or raw string.

::: drip.config.load_config

---

## Differentiable Hydrology & Neural Engine

### `drip.NeuralTrainer`
Candle-based neural parameter regionalization engine executing in pure Rust.

```python
class NeuralTrainer:
    def __init__(
        self,
        subbasin_areas_m2: list[float],
        subbasin_to_reach: list[int],
        downstream_reaches: list[int | None],
        in_features: int,
        bounds_min: list[float],
        bounds_max: list[float],
        reach_lengths_m: list[float] | None = None,
        reach_slopes: list[float] | None = None,
        dt_seconds: float = 86400.0,
        config: ModelConfig | None = None,
    ) -> None: ...

    def train(
        self,
        attributes: np.ndarray,            # [N_subbasins, in_features]
        precip_mm: np.ndarray,             # [T, N_subbasins]
        temp_c: np.ndarray,                # [T, N_subbasins]
        gauge_indices: list[int],
        gauge_observations: list[np.ndarray],
        gauge_weights: list[float],
        epochs: int = 100,
        lr: float = 0.03,
    ) -> list[float]:
        """Train neural parameter network with AdamW in pure Rust, releasing the GIL. Returns loss history."""
        ...

    def predict_parameters(self, attributes: np.ndarray) -> np.ndarray:
        """Predict physical parameters from static attributes. Returns array of shape [N_subbasins, N_params]."""
        ...

    def simulate(
        self,
        attributes: np.ndarray,
        precip_mm: np.ndarray,
        temp_c: np.ndarray,
    ) -> np.ndarray:
        """Forward simulate all reaches with current neural parameters. Returns array of shape [T, N_reaches]."""
        ...
```

---

## AI & Calibration Functions

### `drip.calibrate`
Calibrates model parameters using Dynamically Dimensioned Search (DDS).

::: drip.ai.calibrate

### `drip.ai.calculate_signatures`
Calculates hydrological efficiency signatures (KGE, NSE, Pearson $r$, $\alpha$ variability, $\beta$ bias, PBIAS, RMSE).

::: drip.ai.calculate_signatures

### `drip.ai.design_model`
Selects physics formulations for a catchment from a natural-language description (expert rules or LLM).

::: drip.ai.design_model

### `drip.ai.diagnose`
Analyzes simulated vs observed hydrograph signatures and produces error diagnosis notes.

::: drip.ai.diagnose

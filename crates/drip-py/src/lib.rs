// Copyright 2026 Overbank Labs LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use std::borrow::Cow;
#[cfg(feature = "diff")]
use candle_core::{Device, Tensor};
#[cfg(feature = "diff")]
use drip_hydrology::diff::{DiffDripModel, DiffTrainer};
use drip_hydrology::parallel::{effective_threads, with_thread_pool};
use drip_hydrology::{
    available_threads, export_catalog_json, for_each_aquifer_param, for_each_hru_bool_param,
    for_each_hru_f64_param, for_each_reach_f64_param, get_num_threads, is_vector_param_name,
    set_num_threads, valid_hru_param_names, AquiferParams, AquiferState, BaseflowOption,
    CanopyOption, DripModel, EtOption, Forcing, ForcingView, GroundwaterOption, HruParams, HruState,
    InfiltrationOption, LateralConnection, LateralGwOption, ModelConfig, ModelPreset,
    PercolationOption, RainSnowOption, ReachNetwork, ReachParams, ReachState, RoutingOption,
    SnowOption, StreamAquiferOption, TransformOption, SCHEMA_VERSION,
};
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn,
    PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

const MAX_GRID_CELLS: usize = 100_000_000;

fn default_schema_version() -> u32 {
    SCHEMA_VERSION
}

/// Wrap a result dictionary in Python's dict-compatible `drip.results.SimulationResult`.
fn wrap_simulation_result<'py>(
    py: Python<'py>,
    dict: Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let mod_res = py.import("drip.results")?;
    mod_res.getattr("SimulationResult")?.call1((dict,))
}

#[derive(Clone, Copy)]
enum SliceLayout {
    Time1D,
    Spatial2D(usize),
    Grid3D(usize),
}

impl SliceLayout {
    #[inline]
    fn from_shape(shape: &[usize]) -> Self {
        match shape.len() {
            1 => Self::Time1D,
            2 => Self::Spatial2D(shape[1]),
            3 => Self::Grid3D(shape[1] * shape[2]),
            _ => unreachable!(),
        }
    }

    #[inline]
    fn index(self, t: usize, hru_i: usize, cell_idx: usize) -> usize {
        match self {
            Self::Time1D => t,
            Self::Spatial2D(cols) => t * cols + hru_i.min(cols - 1),
            Self::Grid3D(stride) => t * stride + cell_idx,
        }
    }
}

/// Zero-copy read-only forcing & reach-control view backed directly by NumPy slices for timestep `t`.
struct NumpyForcingView<'a> {
    t: usize,
    active_indices: Option<&'a [usize]>,
    p: (&'a [f64], SliceLayout),
    temp: (&'a [f64], SliceLayout),
    rad: Option<(&'a [f64], SliceLayout)>,
    vp: Option<(&'a [f64], SliceLayout)>,
    ws: Option<(&'a [f64], SliceLayout)>,
    pet: Option<(&'a [f64], SliceLayout)>,
    month: Option<(&'a [u8], SliceLayout)>,
    t_min: Option<(&'a [f64], SliceLayout)>,
    t_max: Option<(&'a [f64], SliceLayout)>,
    day_of_year: Option<&'a [f64]>,
    hour_of_day: Option<&'a [f64]>,
    reach_inflows: Option<(&'a [f64], usize)>,
    reach_diversions: Option<(&'a [f64], usize)>,
    reservoir_releases: Option<(&'a [f64], usize)>,
}

impl<'a> ForcingView for NumpyForcingView<'a> {
    #[inline]
    fn forcing_for(&self, hru_i: usize) -> Forcing {
        let cell_idx = self.active_indices.map(|idx| idx[hru_i]).unwrap_or(hru_i);
        let t = self.t;
        let p = self.p.0[self.p.1.index(t, hru_i, cell_idx)];
        let temp = self.temp.0[self.temp.1.index(t, hru_i, cell_idx)];
        let s_rad = self
            .rad
            .map(|(s, l)| s[l.index(t, hru_i, cell_idx)])
            .unwrap_or(200.0);
        let vp = self
            .vp
            .map(|(s, l)| s[l.index(t, hru_i, cell_idx)])
            .unwrap_or(1.2);
        let ws = self
            .ws
            .map(|(s, l)| s[l.index(t, hru_i, cell_idx)])
            .unwrap_or(2.0);
        let pet_mm = self.pet.map(|(s, l)| s[l.index(t, hru_i, cell_idx)]);
        let month = self.month.map(|(s, l)| s[l.index(t, hru_i, cell_idx)]);
        let temp_min_c = self
            .t_min
            .map(|(s, l)| s[l.index(t, hru_i, cell_idx)])
            .unwrap_or(temp - 5.0);
        let temp_max_c = self
            .t_max
            .map(|(s, l)| s[l.index(t, hru_i, cell_idx)])
            .unwrap_or(temp + 5.0);

        Forcing {
            precip_mm: p,
            temp_c: temp,
            temp_min_c,
            temp_max_c,
            solar_rad_w_m2: s_rad,
            vapor_pressure_kpa: vp,
            wind_speed_m_s: ws,
            pet_mm,
            month,
            day_of_year: self.day_of_year.map(|s| s[t]),
            hour_of_day: self.hour_of_day.map(|s| s[t]),
        }
    }

    #[inline]
    fn first_month(&self) -> Option<u8> {
        let cell_idx = self.active_indices.and_then(|idx| idx.first().copied()).unwrap_or(0);
        self.month.map(|(s, l)| s[l.index(self.t, 0, cell_idx)])
    }

    #[inline]
    fn reach_boundary_inflow(&self, reach_idx: usize) -> f64 {
        self.reach_inflows
            .map(|(s, n_r)| s[self.t * n_r + reach_idx])
            .unwrap_or(0.0)
    }

    #[inline]
    fn reach_diversion(&self, reach_idx: usize) -> f64 {
        self.reach_diversions
            .map(|(s, n_r)| s[self.t * n_r + reach_idx])
            .unwrap_or(0.0)
    }

    #[inline]
    fn reach_prescribed_release(&self, reach_idx: usize) -> Option<f64> {
        self.reservoir_releases.and_then(|(s, n_r)| {
            let v = s[self.t * n_r + reach_idx];
            if v.is_finite() && v >= 0.0 {
                Some(v)
            } else {
                None
            }
        })
    }
}

/// Single-step view pairing a `Forcing` slice with optional per-reach controls.
struct StepControlView<'a> {
    forcings: &'a [Forcing],
    reach_inflows: Option<&'a [f64]>,
    reach_diversions: Option<&'a [f64]>,
    reservoir_releases: Option<&'a [f64]>,
}

impl<'a> ForcingView for StepControlView<'a> {
    #[inline]
    fn forcing_for(&self, hru_i: usize) -> Forcing {
        self.forcings.forcing_for(hru_i)
    }

    #[inline]
    fn first_month(&self) -> Option<u8> {
        self.forcings.first_month()
    }

    #[inline]
    fn reach_boundary_inflow(&self, reach_idx: usize) -> f64 {
        self.reach_inflows
            .and_then(|s| s.get(reach_idx).copied())
            .unwrap_or(0.0)
    }

    #[inline]
    fn reach_diversion(&self, reach_idx: usize) -> f64 {
        self.reach_diversions
            .and_then(|s| s.get(reach_idx).copied())
            .unwrap_or(0.0)
    }

    #[inline]
    fn reach_prescribed_release(&self, reach_idx: usize) -> Option<f64> {
        self.reservoir_releases
            .and_then(|s| s.get(reach_idx).copied())
            .filter(|v| v.is_finite() && *v >= 0.0)
    }
}

fn parse_timestamps_py<'py>(
    py: Python<'py>,
    timestamps: &Bound<'py, PyAny>,
    n_steps: usize,
) -> PyResult<(Vec<u8>, Vec<f64>, Vec<f64>)> {
    let ts_mod = py.import("drip.timestamps")?;
    let res = ts_mod.call_method1("parse_timestamps", (timestamps, n_steps))?;
    let (m_arr, d_arr, h_arr): (
        PyReadonlyArray1<'py, u8>,
        PyReadonlyArray1<'py, f64>,
        PyReadonlyArray1<'py, f64>,
    ) = res.extract()?;
    Ok((
        m_arr.as_array().to_vec(),
        d_arr.as_array().to_vec(),
        h_arr.as_array().to_vec(),
    ))
}

fn normalize_reach_series_py<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    n_steps: usize,
    n_reaches: usize,
    name: &str,
    fill: f64,
) -> PyResult<Vec<f64>> {
    let ts_mod = py.import("drip.timestamps")?;
    let arr_obj = ts_mod.call_method1(
        "normalize_reach_series",
        (data, n_steps, n_reaches, name, fill),
    )?;
    let arr: PyReadonlyArray2<'py, f64> = arr_obj.extract()?;
    Ok(array2_to_cow_f64(&arr).into_owned())
}

fn normalize_step_reach_vec_py<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    n_reaches: usize,
    name: &str,
    fill: f64,
) -> PyResult<Vec<f64>> {
    let ts_mod = py.import("drip.timestamps")?;
    let arr_obj = ts_mod.call_method1("normalize_step_reach_vec", (data, n_reaches, name, fill))?;
    let arr: PyReadonlyArray1<'py, f64> = arr_obj.extract()?;
    Ok(arr.as_array().to_vec())
}

fn array_to_cow_f64<'a, 'py>(arr: &'a PyReadonlyArrayDyn<'py, f64>) -> Cow<'a, [f64]> {
    match arr.as_slice() {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(arr.as_array().iter().copied().collect()),
    }
}

fn array_to_cow_u8<'a, 'py>(arr: &'a PyReadonlyArrayDyn<'py, u8>) -> Cow<'a, [u8]> {
    match arr.as_slice() {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(arr.as_array().iter().copied().collect()),
    }
}

fn array2_to_cow_f64<'a, 'py>(arr: &'a PyReadonlyArray2<'py, f64>) -> Cow<'a, [f64]> {
    match arr.as_slice() {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(arr.as_array().iter().copied().collect()),
    }
}

fn array2_to_cow_bool<'a, 'py>(arr: &'a PyReadonlyArray2<'py, bool>) -> Cow<'a, [bool]> {
    match arr.as_slice() {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(arr.as_array().iter().copied().collect()),
    }
}

fn validate_forcing_shape(
    name: &str,
    shape: &[usize],
    n_steps: usize,
    n_hrus: usize,
    grid_shape: Option<(usize, usize)>,
) -> PyResult<()> {
    if shape.is_empty() || shape.len() > 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Forcing '{name}' must be 1D, 2D, or 3D, got shape {shape:?}"
        )));
    }
    if shape[0] != n_steps {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Forcing '{name}' timestep length {} does not match precip_mm length {n_steps}",
            shape[0]
        )));
    }
    if shape.len() == 2 && shape[1] != n_hrus && shape[1] != 1 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "2D forcing '{name}' has {} spatial columns, expected {n_hrus} HRUs (or 1)",
            shape[1]
        )));
    }
    if shape.len() == 3 {
        let Some((ny, nx)) = grid_shape else {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "3D forcing '{name}' (shape {shape:?}) requires a gridded model"
            )));
        };
        if shape[1] != ny || shape[2] != nx {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "3D forcing '{name}' spatial shape ({}, {}) does not match grid_shape ({ny}, {nx})",
                shape[1], shape[2]
            )));
        }
    }
    Ok(())
}

enum StepInput<'py> {
    Scalar(f64),
    Array(Cow<'py, [f64]>),
}

impl<'py> StepInput<'py> {
    fn from_py(
        name: &str,
        obj: &'py Bound<'py, PyAny>,
        n_hrus: usize,
        grid_shape: Option<(usize, usize)>,
    ) -> PyResult<Self> {
        if let Ok(val) = obj.extract::<f64>() {
            return Ok(Self::Scalar(val));
        }
        let arr = obj.extract::<PyReadonlyArrayDyn<'py, f64>>()?;
        let shape = arr.shape().to_vec();
        let data: Vec<f64> = match arr.as_slice() {
            Ok(s) => s.to_vec(),
            Err(_) => arr.as_array().iter().copied().collect(),
        };
        match shape.len() {
            1 => {
                let valid_grid = grid_shape.map(|(ny, nx)| data.len() == ny * nx).unwrap_or(false);
                if data.len() != 1 && data.len() != n_hrus && !valid_grid {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "1D step forcing '{name}' length {} does not match n_hrus ({n_hrus})",
                        data.len()
                    )));
                }
            }
            2 => {
                let Some((ny, nx)) = grid_shape else {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "2D step forcing '{name}' requires a gridded model"
                    )));
                };
                if shape[0] != ny || shape[1] != nx {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "2D step forcing '{name}' shape ({}, {}) does not match grid_shape ({ny}, {nx})",
                        shape[0], shape[1]
                    )));
                }
            }
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Step forcing '{name}' must be a scalar, 1D, or 2D array, got shape {shape:?}"
                )));
            }
        }
        Ok(Self::Array(Cow::Owned(data)))
    }

    fn value_for(&self, hru_i: usize, cell_idx: usize) -> f64 {
        match self {
            Self::Scalar(v) => *v,
            Self::Array(slice) => {
                if slice.len() == 1 {
                    slice[0]
                } else if cell_idx < slice.len() {
                    slice[cell_idx]
                } else {
                    slice[hru_i]
                }
            }
        }
    }
}

/// Parse string into RainSnowOption
fn parse_rain_snow(s: &str) -> PyResult<RainSnowOption> {
    match s.to_lowercase().as_str() {
        "threshold" => Ok(RainSnowOption::Threshold),
        "linear_ramp" => Ok(RainSnowOption::LinearRamp),
        "wet_bulb" => Ok(RainSnowOption::WetBulb),
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!("Invalid rain_snow option: {s}"))),
    }
}

/// Parse string into CanopyOption
fn parse_canopy(s: &str) -> PyResult<CanopyOption> {
    match s.to_lowercase().as_str() {
        "bucket" => Ok(CanopyOption::Bucket),
        "rutter" => Ok(CanopyOption::Rutter),
        "gash" => Ok(CanopyOption::Gash),
        "modified_rutter" => Ok(CanopyOption::ModifiedRutter),
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!("Invalid canopy option: {s}"))),
    }
}

/// Parse string into SnowOption
fn parse_snow(s: &str) -> PyResult<SnowOption> {
    match s.to_lowercase().as_str() {
        "temp_index" => Ok(SnowOption::TempIndex),
        "temp_index_rad" => Ok(SnowOption::TempIndexRad),
        "energy_balance_2layer" => Ok(SnowOption::EnergyBalance2Layer),
        "hbv_snow" | "hbv" => Ok(SnowOption::HbvSnow),
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!("Invalid snow option: {s}"))),
    }
}

/// Parse string into EtOption
fn parse_et(s: &str) -> PyResult<EtOption> {
    match s.to_lowercase().as_str() {
        "penman_monteith" => Ok(EtOption::PenmanMonteith),
        "priestley_taylor" => Ok(EtOption::PriestleyTaylor),
        "hargreaves" => Ok(EtOption::Hargreaves),
        "passthrough" => Ok(EtOption::Passthrough),
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!("Invalid et option: {s}"))),
    }
}

/// Parse string into InfiltrationOption
fn parse_infiltration(s: &str) -> PyResult<InfiltrationOption> {
    match s.to_lowercase().as_str() {
        "vic_variable_infiltration" | "vic" => Ok(InfiltrationOption::VicVariableInfiltration),
        "green_ampt" => Ok(InfiltrationOption::GreenAmpt),
        "curve_number" => Ok(InfiltrationOption::CurveNumber),
        "initial_constant" | "initial_and_constant" => Ok(InfiltrationOption::InitialConstant),
        "noah_mp_schaake" | "noah_mp" | "schaake" => Ok(InfiltrationOption::NoahMpSchaake),
        "swat_curve_number" | "swat_cn" => Ok(InfiltrationOption::SwatCurveNumber),
        "topmodel_saturation" | "topmodel" => Ok(InfiltrationOption::TopmodelSaturation),
        "hbv_beta" | "hbv" => Ok(InfiltrationOption::HbvBeta),
        "richards_1d_finite_vol" => Ok(InfiltrationOption::Richards1DFiniteVol),
        "wflow_sbm" | "wflow" | "sbm" => Ok(InfiltrationOption::WflowSbm),
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!("Invalid infiltration option: {s}"))),
    }
}

/// Parse string into TransformOption
fn parse_transform(s: &str) -> PyResult<TransformOption> {
    match s.to_lowercase().as_str() {
        "passthrough" => Ok(TransformOption::Passthrough),
        "scs_unit_hydrograph" | "scs_uh" | "scs" => Ok(TransformOption::ScsUnitHydrograph),
        "clark_unit_hydrograph" | "clark_uh" | "clark" => Ok(TransformOption::ClarkUnitHydrograph),
        "custom_unit_hydrograph" | "custom_uh" | "custom" => Ok(TransformOption::CustomUnitHydrograph),
        "swat_surface_lag" | "swat_surlag" | "surlag" => Ok(TransformOption::SwatSurfaceLag),
        "kinematic_wave" | "kw" => Ok(TransformOption::KinematicWave),
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!("Invalid transform option: {s}"))),
    }
}

/// Parse string into PercolationOption
fn parse_percolation(s: &str) -> PyResult<PercolationOption> {
    match s.to_lowercase().as_str() {
        "brooks_corey" => Ok(PercolationOption::BrooksCorey),
        "van_genuchten" => Ok(PercolationOption::VanGenuchten),
        "linear_bucket" => Ok(PercolationOption::LinearBucket),
        "swat_storage_routing" | "swat" => Ok(PercolationOption::SwatStorageRouting),
        "wflow_sbm" | "wflow" | "sbm" => Ok(PercolationOption::WflowSbm),
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!("Invalid percolation option: {s}"))),
    }
}

/// Parse string into ModelPreset
fn parse_preset(s: &str) -> PyResult<ModelPreset> {
    match s.to_lowercase().as_str() {
        "hec_hms" | "hms" | "hec" => Ok(ModelPreset::HecHms),
        "vic" | "vic_3l" => Ok(ModelPreset::Vic),
        "wrf_hydro" | "wrf" | "nwm" => Ok(ModelPreset::WrfHydro),
        "swat" => Ok(ModelPreset::Swat),
        "topmodel" => Ok(ModelPreset::Topmodel),
        "hbv" | "hbv_96" => Ok(ModelPreset::Hbv),
        "wflow_sbm" | "wflow" | "sbm" => Ok(ModelPreset::WflowSbm),
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!("Invalid model preset: {s}"))),
    }
}

/// Parse string into BaseflowOption
fn parse_baseflow(s: &str) -> PyResult<BaseflowOption> {
    match s.to_lowercase().as_str() {
        "arno" => Ok(BaseflowOption::Arno),
        "topmodel" => Ok(BaseflowOption::Topmodel),
        "linear_reservoir" => Ok(BaseflowOption::LinearReservoir),
        "power_law" => Ok(BaseflowOption::PowerLaw),
        "wflow_sbm" | "wflow" | "sbm" => Ok(BaseflowOption::WflowSbm),
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!("Invalid baseflow option: {s}"))),
    }
}

/// Parse string into GroundwaterOption
fn parse_groundwater(s: &str) -> PyResult<GroundwaterOption> {
    match s.to_lowercase().as_str() {
        "passive" => Ok(GroundwaterOption::Passive),
        "linear_reservoir" => Ok(GroundwaterOption::LinearReservoir),
        "nonlinear_power_law" => Ok(GroundwaterOption::NonlinearPowerLaw),
        "unconfined_water_table" => Ok(GroundwaterOption::UnconfinedWaterTable),
        "karst_dual_porosity" => Ok(GroundwaterOption::KarstDualPorosity),
        "wflow_sbm" | "wflow" | "sbm" => Ok(GroundwaterOption::WflowSbm),
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!("Invalid groundwater option: {s}"))),
    }
}

/// Parse string into LateralGwOption
fn parse_lateral_gw(s: &str) -> PyResult<LateralGwOption> {
    match s.to_lowercase().as_str() {
        "isolated" => Ok(LateralGwOption::Isolated),
        "topographic_boussinesq" => Ok(LateralGwOption::TopographicBoussinesq),
        "darcy_network" => Ok(LateralGwOption::DarcyNetwork),
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!("Invalid lateral_gw option: {s}"))),
    }
}

/// Parse string into StreamAquiferOption
fn parse_stream_aquifer(s: &str) -> PyResult<StreamAquiferOption> {
    match s.to_lowercase().as_str() {
        "one_way_gaining" => Ok(StreamAquiferOption::OneWayGaining),
        "riverbed_conductance" => Ok(StreamAquiferOption::RiverbedConductance),
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!("Invalid stream_aquifer option: {s}"))),
    }
}

/// Parse string into RoutingOption
fn parse_routing(s: &str) -> PyResult<RoutingOption> {
    match s.to_lowercase().as_str() {
        "muskingum_cunge" => Ok(RoutingOption::MuskingumCunge),
        "impulse_response" => Ok(RoutingOption::ImpulseResponse),
        "kinematic_wave" => Ok(RoutingOption::KinematicWave),
        "lumped_lag" => Ok(RoutingOption::LumpedLag),
        "muskingum" => Ok(RoutingOption::Muskingum),
        "level_pool_reservoir" | "level_pool" | "reservoir" => Ok(RoutingOption::LevelPoolReservoir),
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!("Invalid routing option: {s}"))),
    }
}

#[pyclass(name = "ModelConfig", module = "drip._drip")]
#[derive(Clone)]
pub struct PyModelConfig {
    pub inner: ModelConfig,
}

#[pymethods]
impl PyModelConfig {
    #[new]
    #[pyo3(signature = (
        rain_snow = "threshold",
        canopy = "bucket",
        snow = "temp_index",
        et = "penman_monteith",
        infiltration = "vic_variable_infiltration",
        percolation = "brooks_corey",
        baseflow = "arno",
        transform = "passthrough",
        groundwater = "unconfined_water_table",
        lateral_gw = "isolated",
        stream_aquifer = "one_way_gaining",
        routing = "muskingum_cunge",
        dt_seconds = 86400.0,
    ))]
    fn new(
        rain_snow: &str,
        canopy: &str,
        snow: &str,
        et: &str,
        infiltration: &str,
        percolation: &str,
        baseflow: &str,
        transform: &str,
        groundwater: &str,
        lateral_gw: &str,
        stream_aquifer: &str,
        routing: &str,
        dt_seconds: f64,
    ) -> PyResult<Self> {
        if !dt_seconds.is_finite() || dt_seconds <= 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "dt_seconds must be finite and strictly positive, got {dt_seconds}"
            )));
        }
        let inner = ModelConfig {
            rain_snow: parse_rain_snow(rain_snow)?,
            canopy: parse_canopy(canopy)?,
            snow: parse_snow(snow)?,
            et: parse_et(et)?,
            infiltration: parse_infiltration(infiltration)?,
            percolation: parse_percolation(percolation)?,
            baseflow: parse_baseflow(baseflow)?,
            transform: parse_transform(transform)?,
            groundwater: parse_groundwater(groundwater)?,
            lateral_gw: parse_lateral_gw(lateral_gw)?,
            stream_aquifer: parse_stream_aquifer(stream_aquifer)?,
            routing: parse_routing(routing)?,
            dt_seconds,
        };
        Ok(Self { inner })
    }

    #[staticmethod]
    fn from_preset(preset: &str) -> PyResult<Self> {
        let p = parse_preset(preset)?;
        Ok(Self { inner: ModelConfig::from_preset(p) })
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let json_str = serde_json::to_string(&self.inner).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("Serialization error: {e}"))
        })?;
        let json_mod = py.import("json")?;
        let parsed = json_mod.call_method1("loads", (json_str,))?;
        Ok(parsed.downcast_into::<PyDict>()?)
    }

    fn __repr__(&self) -> String {
        format!("{:#?}", self.inner)
    }

    fn __getnewargs__<'py>(&self, py: Python<'py>) -> Bound<'py, PyTuple> {
        PyTuple::empty(py)
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = serde_json::to_vec(&self.inner).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("ModelConfig pickle error: {e}"))
        })?;
        Ok(PyBytes::new(py, &bytes))
    }

    fn __setstate__(&mut self, state: &Bound<'_, PyBytes>) -> PyResult<()> {
        let cfg: ModelConfig = serde_json::from_slice(state.as_bytes()).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("ModelConfig unpickle error: {e}"))
        })?;
        if !cfg.dt_seconds.is_finite() || cfg.dt_seconds <= 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Invalid ModelConfig dt_seconds: {}",
                cfg.dt_seconds
            )));
        }
        self.inner = cfg;
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
struct SerializablePyModel {
    #[serde(default = "default_schema_version")]
    schema_version: u32,
    inner: DripModel,
    grid_shape: Option<(usize, usize)>,
    active_mask: Option<Vec<bool>>,
    active_indices: Option<Vec<usize>>,
}

#[pyclass(name = "Model", module = "drip._drip")]
#[derive(Clone)]
pub struct PyModel {
    pub inner: DripModel,
    #[pyo3(get)]
    pub grid_shape: Option<(usize, usize)>,
    #[pyo3(get)]
    pub active_mask: Option<Vec<bool>>,
    #[pyo3(get)]
    pub active_indices: Option<Vec<usize>>,
}

#[pymethods]
impl PyModel {
    #[new]
    #[pyo3(signature = (config = None))]
    fn new(config: Option<PyModelConfig>) -> PyResult<Self> {
        let mut model = DripModel::lumped_default();
        if let Some(cfg) = config {
            model.config = cfg.inner;
        }
        Ok(Self {
            inner: model,
            grid_shape: None,
            active_mask: None,
            active_indices: None,
        })
    }

    /// Create a single-catchment model initialized with standard literature defaults for a preset.
    /// Optionally override physics stages with `config` while retaining the preset's soil layering and initial states.
    #[staticmethod]
    #[pyo3(signature = (preset, config = None))]
    fn from_preset(preset: &str, config: Option<PyModelConfig>) -> PyResult<Self> {
        let p = parse_preset(preset)?;
        let mut model = DripModel::from_preset(p);
        if let Some(cfg) = config {
            model.config = cfg.inner;
            model
                .validate_integrity()
                .map_err(pyo3::exceptions::PyValueError::new_err)?;
        }
        Ok(Self {
            inner: model,
            grid_shape: None,
            active_mask: None,
            active_indices: None,
        })
    }

    /// Construct a distributed watershed model with arbitrary subbasins, reach network DAG, and aquifers
    #[staticmethod]
    #[pyo3(signature = (
        config,
        subbasin_areas_m2,
        subbasin_to_reach,
        downstream_reaches,
        reach_lengths_m = None,
        reach_widths_m = None,
        reach_slopes = None,
        lateral_connections = None,
        routing_overrides = None,
        diversion_targets = None,
        diversion_thresholds = None,
        diversion_fractions = None,
        preset = None,
        infiltration_overrides = None,
        transform_overrides = None,
    ))]
    fn distributed(
        config: PyModelConfig,
        subbasin_areas_m2: Vec<f64>,
        subbasin_to_reach: Vec<usize>,
        downstream_reaches: Vec<Option<usize>>,
        reach_lengths_m: Option<Vec<f64>>,
        reach_widths_m: Option<Vec<f64>>,
        reach_slopes: Option<Vec<f64>>,
        lateral_connections: Option<Vec<(usize, usize, f64, f64, f64)>>,
        routing_overrides: Option<Vec<Option<String>>>,
        diversion_targets: Option<Vec<Option<usize>>>,
        diversion_thresholds: Option<Vec<f64>>,
        diversion_fractions: Option<Vec<f64>>,
        preset: Option<&str>,
        infiltration_overrides: Option<Vec<Option<String>>>,
        transform_overrides: Option<Vec<Option<String>>>,
    ) -> PyResult<Self> {
        let n_hrus = subbasin_areas_m2.len();
        let n_reaches = downstream_reaches.len();

        let (hru_tpl, hru_state_tpl, aq_tpl, aq_state_tpl, reach_tpl, reach_state_tpl) =
            if let Some(p_str) = preset {
                let p = parse_preset(p_str)?;
                let (_cfg, hp, hs, ap, as_, rp, rs) = DripModel::preset_defaults(p);
                (hp, hs, ap, as_, rp, rs)
            } else {
                (
                    HruParams::default(),
                    HruState::default(),
                    AquiferParams::default(),
                    AquiferState::default(),
                    ReachParams::default(),
                    ReachState::default(),
                )
            };

        let hru_to_reach = subbasin_to_reach
            .into_iter()
            .map(|r_idx| (r_idx, 1.0))
            .collect();

        let network = if let Some(divs) = &diversion_targets {
            ReachNetwork::new_with_diversions(downstream_reaches, divs.clone(), hru_to_reach)
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(e))?
        } else {
            ReachNetwork::new(downstream_reaches, hru_to_reach)
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(e))?
        };

        let mut hrus_params = Vec::with_capacity(n_hrus);
        let mut hrus_state = Vec::with_capacity(n_hrus);
        let mut aquifer_params = Vec::with_capacity(n_hrus);
        let mut aquifer_state = Vec::with_capacity(n_hrus);

        for (i, &area) in subbasin_areas_m2.iter().enumerate() {
            let mut hru_p = hru_tpl.clone();
            hru_p.area_m2 = area;
            if let Some(overrides) = &infiltration_overrides {
                if let Some(Some(s)) = overrides.get(i) {
                    hru_p.infiltration_override = Some(parse_infiltration(s)?);
                }
            }
            if let Some(overrides) = &transform_overrides {
                if let Some(Some(s)) = overrides.get(i) {
                    hru_p.transform_override = Some(parse_transform(s)?);
                }
            }
            hrus_params.push(hru_p);
            hrus_state.push(hru_state_tpl.clone());

            let mut aq_p = aq_tpl.clone();
            aq_p.area_m2 = area;
            aquifer_params.push(aq_p);
            aquifer_state.push(aq_state_tpl.clone());
        }

        let mut reach_params = Vec::with_capacity(n_reaches);
        let mut reach_state = Vec::with_capacity(n_reaches);

        for i in 0..n_reaches {
            let mut rp = reach_tpl.clone();
            if let Some(lens) = &reach_lengths_m {
                if let Some(&l) = lens.get(i) {
                    rp.length_m = l;
                }
            }
            if let Some(widths) = &reach_widths_m {
                if let Some(&w) = widths.get(i) {
                    rp.bottom_width_m = w;
                }
            }
            if let Some(slopes) = &reach_slopes {
                if let Some(&s) = slopes.get(i) {
                    rp.slope = s;
                }
            }
            if let Some(overrides) = &routing_overrides {
                if let Some(Some(s)) = overrides.get(i) {
                    rp.routing_override = Some(parse_routing(s)?);
                }
            }
            if let Some(targets) = &diversion_targets {
                if let Some(&t) = targets.get(i) {
                    rp.diversion_target_reach = t;
                }
            }
            if let Some(threshs) = &diversion_thresholds {
                if let Some(&t) = threshs.get(i) {
                    rp.diversion_threshold_m3_s = t;
                }
            }
            if let Some(fracs) = &diversion_fractions {
                if let Some(&f) = fracs.get(i) {
                    rp.diversion_fraction = f;
                }
            }
            if i < n_hrus {
                rp.connected_aquifer_idx = Some(i);
            }
            reach_params.push(rp);
            reach_state.push(reach_state_tpl.clone());
        }

        let conns = if let Some(lat_list) = lateral_connections {
            lat_list
                .into_iter()
                .map(|(from_idx, to_idx, distance_m, width_m, transmissivity_m2_s)| LateralConnection {
                    from_idx,
                    to_idx,
                    distance_m,
                    width_m,
                    transmissivity_m2_s,
                })
                .collect()
        } else {
            Vec::new()
        };

        let model = DripModel::new(
            config.inner,
            hrus_params,
            hrus_state,
            aquifer_params,
            aquifer_state,
            conns,
            reach_params,
            reach_state,
            network,
        )
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e))?;

        Ok(Self {
            inner: model,
            grid_shape: None,
            active_mask: None,
            active_indices: None,
        })
    }

    /// Construct a 2D raster grid hydrologic model
    #[staticmethod]
    #[pyo3(signature = (
        config,
        shape,
        dx_m = 1000.0,
        dy_m = 1000.0,
        mask = None,
        elevation_m = None,
        slope = None,
        flow_length_m = None,
        overland_manning_n = None,
        overland_downstream = None,
        cell_to_reach = None,
        downstream_reaches = None,
        reach_lengths_m = None,
        reach_widths_m = None,
        reach_slopes = None,
        lateral_connections = None,
        preset = None,
    ))]
    fn grid<'py>(
        config: PyModelConfig,
        shape: (usize, usize),
        dx_m: f64,
        dy_m: f64,
        mask: Option<PyReadonlyArray2<'py, bool>>,
        elevation_m: Option<PyReadonlyArray2<'py, f64>>,
        slope: Option<PyReadonlyArray2<'py, f64>>,
        flow_length_m: Option<PyReadonlyArray2<'py, f64>>,
        overland_manning_n: Option<PyReadonlyArray2<'py, f64>>,
        overland_downstream: Option<Vec<Option<usize>>>,
        cell_to_reach: Option<Vec<usize>>,
        downstream_reaches: Option<Vec<Option<usize>>>,
        reach_lengths_m: Option<Vec<f64>>,
        reach_widths_m: Option<Vec<f64>>,
        reach_slopes: Option<Vec<f64>>,
        lateral_connections: Option<Vec<(usize, usize, f64, f64, f64)>>,
        preset: Option<&str>,
    ) -> PyResult<Self> {
        let (ny, nx) = shape;
        let n_total = ny.checked_mul(nx).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!("Grid shape ({ny}, {nx}) overflows cell count"))
        })?;
        if n_total == 0 || n_total > MAX_GRID_CELLS {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Grid cell count {n_total} must be between 1 and {MAX_GRID_CELLS}"
            )));
        }
        if !dx_m.is_finite() || !dy_m.is_finite() || dx_m <= 0.0 || dy_m <= 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "dx_m and dy_m must be finite and strictly positive",
            ));
        }
        let cell_area = dx_m * dy_m;

        let (hru_tpl, hru_state_tpl, aq_tpl, aq_state_tpl, reach_tpl, reach_state_tpl) =
            if let Some(p_str) = preset {
                let p = parse_preset(p_str)?;
                let (_cfg, hp, hs, ap, as_, rp, rs) = DripModel::preset_defaults(p);
                (hp, hs, ap, as_, rp, rs)
            } else {
                (
                    HruParams::default(),
                    HruState::default(),
                    AquiferParams::default(),
                    AquiferState::default(),
                    ReachParams::default(),
                    ReachState::default(),
                )
            };

        let mask_cow = mask.as_ref().map(array2_to_cow_bool);
        let (active_mask, active_indices) = if let Some(ref m_s) = mask_cow {
            if m_s.len() != n_total {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Mask size {} does not match grid dimensions ({ny} x {nx} = {n_total})",
                    m_s.len()
                )));
            }
            let mut a_mask = Vec::with_capacity(n_total);
            let mut a_indices = Vec::new();
            for (idx, &b) in m_s.iter().enumerate() {
                a_mask.push(b);
                if b {
                    a_indices.push(idx);
                }
            }
            (a_mask, a_indices)
        } else {
            (vec![true; n_total], (0..n_total).collect())
        };

        let n_active = active_indices.len();
        if n_active == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Grid must have at least 1 active cell",
            ));
        }

        fn check_grid_opt<'a, 'py>(
            name: &str,
            opt: &'a Option<PyReadonlyArray2<'py, f64>>,
            ny: usize,
            nx: usize,
        ) -> PyResult<Option<Cow<'a, [f64]>>> {
            if let Some(arr) = opt {
                let sh = arr.shape();
                if sh[0] != ny || sh[1] != nx {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "Grid '{name}' shape ({}, {}) does not match ({ny}, {nx})",
                        sh[0], sh[1]
                    )));
                }
                Ok(Some(array2_to_cow_f64(arr)))
            } else {
                Ok(None)
            }
        }

        let elev_s = check_grid_opt("elevation_m", &elevation_m, ny, nx)?;
        let slope_s = check_grid_opt("slope", &slope, ny, nx)?;
        let fl_s = check_grid_opt("flow_length_m", &flow_length_m, ny, nx)?;
        let man_s = check_grid_opt("overland_manning_n", &overland_manning_n, ny, nx)?;

        let mut hrus_params = Vec::with_capacity(n_active);
        let mut hrus_state = Vec::with_capacity(n_active);
        let mut aquifer_params = Vec::with_capacity(n_active);
        let mut aquifer_state = Vec::with_capacity(n_active);

        let default_fl = (dx_m * dy_m).sqrt();

        for &cell_idx in &active_indices {
            let mut hp = hru_tpl.clone();
            hp.area_m2 = cell_area;
            if let Some(ref s) = elev_s {
                hp.elevation_m = s[cell_idx];
            }
            if let Some(ref s) = slope_s {
                hp.slope = s[cell_idx].max(1e-5);
            }
            if let Some(ref s) = fl_s {
                hp.flow_length_m = s[cell_idx].max(1.0);
            } else {
                hp.flow_length_m = default_fl;
            }
            if let Some(ref s) = man_s {
                hp.overland_manning_n = s[cell_idx].clamp(0.005, 1.0);
            }

            hrus_params.push(hp);
            hrus_state.push(hru_state_tpl.clone());

            let mut ap = aq_tpl.clone();
            ap.area_m2 = cell_area;
            aquifer_params.push(ap);
            aquifer_state.push(aq_state_tpl.clone());
        }

        let (mut network, reach_params, reach_state) = if let Some(ds_reaches) = downstream_reaches {
            let n_reaches = ds_reaches.len();
            if n_reaches == 0 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "downstream_reaches must not be empty",
                ));
            }
            let hru_to_reach = if let Some(c2r) = cell_to_reach {
                if c2r.len() != n_active {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "cell_to_reach length {} does not match active cell count {n_active}",
                        c2r.len()
                    )));
                }
                c2r.into_iter().map(|r| (r, 1.0)).collect()
            } else {
                (0..n_active).map(|i| (i.min(n_reaches - 1), 1.0)).collect()
            };
            let net = ReachNetwork::new(ds_reaches, hru_to_reach)
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(e))?;

            let mut rp_vec = Vec::with_capacity(n_reaches);
            let mut rs_vec = Vec::with_capacity(n_reaches);
            for i in 0..n_reaches {
                let mut rp = reach_tpl.clone();
                if let Some(lens) = &reach_lengths_m {
                    if let Some(&l) = lens.get(i) {
                        rp.length_m = l;
                    }
                }
                if let Some(widths) = &reach_widths_m {
                    if let Some(&w) = widths.get(i) {
                        rp.bottom_width_m = w;
                    }
                }
                if let Some(slopes) = &reach_slopes {
                    if let Some(&s) = slopes.get(i) {
                        rp.slope = s;
                    }
                }
                if i < n_active {
                    rp.connected_aquifer_idx = Some(i);
                }
                rp_vec.push(rp);
                rs_vec.push(reach_state_tpl.clone());
            }
            (net, rp_vec, rs_vec)
        } else {
            let net = ReachNetwork::single_reach(n_active);
            let mut rp = reach_tpl.clone();
            rp.connected_aquifer_idx = Some(0);
            (net, vec![rp], vec![reach_state_tpl.clone()])
        };

        if let Some(ov_down) = overland_downstream {
            network = network
                .with_overland_routing(ov_down)
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(e))?;
        }

        let conns = if let Some(lat_list) = lateral_connections {
            lat_list
                .into_iter()
                .map(|(from_idx, to_idx, distance_m, width_m, transmissivity_m2_s)| LateralConnection {
                    from_idx,
                    to_idx,
                    distance_m,
                    width_m,
                    transmissivity_m2_s,
                })
                .collect()
        } else {
            Vec::new()
        };

        let model = DripModel::new(
            config.inner,
            hrus_params,
            hrus_state,
            aquifer_params,
            aquifer_state,
            conns,
            reach_params,
            reach_state,
            network,
        )
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e))?;

        Ok(Self {
            inner: model,
            grid_shape: Some(shape),
            active_mask: Some(active_mask),
            active_indices: Some(active_indices),
        })
    }

    /// Single timestep step. Accepts scalar floats or 1D/2D grids for all meteorological forcings,
    /// optional `timestamp`, and optional reach water-management controls. Releases the Python GIL.
    #[pyo3(signature = (precip_mm, temp_c, solar_rad=None, vapor_press=None, wind_speed=None, pet=None, month=None, temp_min=None, temp_max=None, num_threads=None, timestamp=None, day_of_year=None, hour_of_day=None, reach_inflows=None, reach_diversions=None, reservoir_releases=None))]
    #[allow(clippy::too_many_arguments)]
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        precip_mm: &Bound<'py, PyAny>,
        temp_c: &Bound<'py, PyAny>,
        solar_rad: Option<&Bound<'py, PyAny>>,
        vapor_press: Option<&Bound<'py, PyAny>>,
        wind_speed: Option<&Bound<'py, PyAny>>,
        pet: Option<&Bound<'py, PyAny>>,
        month: Option<u8>,
        temp_min: Option<&Bound<'py, PyAny>>,
        temp_max: Option<&Bound<'py, PyAny>>,
        num_threads: Option<usize>,
        timestamp: Option<&Bound<'py, PyAny>>,
        day_of_year: Option<f64>,
        hour_of_day: Option<f64>,
        reach_inflows: Option<&Bound<'py, PyAny>>,
        reach_diversions: Option<&Bound<'py, PyAny>>,
        reservoir_releases: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let n_hrus = self.inner.hrus_params.len();
        let n_reaches = self.inner.reach_params.len();

        let (eff_month, eff_doy, eff_hod) = if let Some(ts) = timestamp {
            let ts_mod = py.import("drip.timestamps")?;
            let (m_ts, d_ts, h_ts): (u8, f64, f64) =
                ts_mod.call_method1("parse_single_timestamp", (ts,))?.extract()?;
            (
                month.or(Some(m_ts)),
                day_of_year.or(Some(d_ts)),
                hour_of_day.or(Some(h_ts)),
            )
        } else {
            (month, day_of_year, hour_of_day)
        };

        let r_inflows = reach_inflows
            .map(|d| normalize_step_reach_vec_py(py, d, n_reaches, "reach_inflows", 0.0))
            .transpose()?;
        let r_divs = reach_diversions
            .map(|d| normalize_step_reach_vec_py(py, d, n_reaches, "reach_diversions", 0.0))
            .transpose()?;
        let r_rels = reservoir_releases
            .map(|d| normalize_step_reach_vec_py(py, d, n_reaches, "reservoir_releases", f64::NAN))
            .transpose()?;

        let p_in = StepInput::from_py("precip_mm", precip_mm, n_hrus, self.grid_shape)?;
        let t_in = StepInput::from_py("temp_c", temp_c, n_hrus, self.grid_shape)?;
        let rad_in = solar_rad
            .map(|a| StepInput::from_py("solar_rad", a, n_hrus, self.grid_shape))
            .transpose()?;
        let vp_in = vapor_press
            .map(|a| StepInput::from_py("vapor_press", a, n_hrus, self.grid_shape))
            .transpose()?;
        let ws_in = wind_speed
            .map(|a| StepInput::from_py("wind_speed", a, n_hrus, self.grid_shape))
            .transpose()?;
        let pet_in = pet
            .map(|a| StepInput::from_py("pet", a, n_hrus, self.grid_shape))
            .transpose()?;
        let tmin_in = temp_min
            .map(|a| StepInput::from_py("temp_min", a, n_hrus, self.grid_shape))
            .transpose()?;
        let tmax_in = temp_max
            .map(|a| StepInput::from_py("temp_max", a, n_hrus, self.grid_shape))
            .transpose()?;

        let all_scalar = matches!(p_in, StepInput::Scalar(_))
            && matches!(t_in, StepInput::Scalar(_))
            && matches!(rad_in, None | Some(StepInput::Scalar(_)))
            && matches!(vp_in, None | Some(StepInput::Scalar(_)))
            && matches!(ws_in, None | Some(StepInput::Scalar(_)))
            && matches!(pet_in, None | Some(StepInput::Scalar(_)))
            && matches!(tmin_in, None | Some(StepInput::Scalar(_)))
            && matches!(tmax_in, None | Some(StepInput::Scalar(_)));

        let is_grid = self.grid_shape.is_some();
        let step_forcings: Vec<Forcing> = if all_scalar {
            let p_val = p_in.value_for(0, 0);
            let t_val = t_in.value_for(0, 0);
            vec![Forcing {
                precip_mm: p_val,
                temp_c: t_val,
                temp_min_c: tmin_in.as_ref().map(|x| x.value_for(0, 0)).unwrap_or(t_val - 5.0),
                temp_max_c: tmax_in.as_ref().map(|x| x.value_for(0, 0)).unwrap_or(t_val + 5.0),
                solar_rad_w_m2: rad_in.as_ref().map(|x| x.value_for(0, 0)).unwrap_or(200.0),
                vapor_pressure_kpa: vp_in.as_ref().map(|x| x.value_for(0, 0)).unwrap_or(1.2),
                wind_speed_m_s: ws_in.as_ref().map(|x| x.value_for(0, 0)).unwrap_or(2.0),
                pet_mm: pet_in.as_ref().map(|x| x.value_for(0, 0)),
                month: eff_month,
                day_of_year: eff_doy,
                hour_of_day: eff_hod,
            }]
        } else {
            let mut v = Vec::with_capacity(n_hrus);
            for hru_i in 0..n_hrus {
                let cell_idx = self.active_indices.as_ref().map(|idx| idx[hru_i]).unwrap_or(hru_i);
                let p = p_in.value_for(hru_i, cell_idx);
                let t = t_in.value_for(hru_i, cell_idx);
                v.push(Forcing {
                    precip_mm: p,
                    temp_c: t,
                    temp_min_c: tmin_in.as_ref().map(|x| x.value_for(hru_i, cell_idx)).unwrap_or(t - 5.0),
                    temp_max_c: tmax_in.as_ref().map(|x| x.value_for(hru_i, cell_idx)).unwrap_or(t + 5.0),
                    solar_rad_w_m2: rad_in.as_ref().map(|x| x.value_for(hru_i, cell_idx)).unwrap_or(200.0),
                    vapor_pressure_kpa: vp_in.as_ref().map(|x| x.value_for(hru_i, cell_idx)).unwrap_or(1.2),
                    wind_speed_m_s: ws_in.as_ref().map(|x| x.value_for(hru_i, cell_idx)).unwrap_or(2.0),
                    pet_mm: pet_in.as_ref().map(|x| x.value_for(hru_i, cell_idx)),
                    month: eff_month,
                    day_of_year: eff_doy,
                    hour_of_day: eff_hod,
                });
            }
            v
        };

        let inner = &mut self.inner;
        let view = StepControlView {
            forcings: &step_forcings,
            reach_inflows: r_inflows.as_deref(),
            reach_diversions: r_divs.as_deref(),
            reservoir_releases: r_rels.as_deref(),
        };
        let out = py.allow_threads(|| inner.step_with_view(&view, num_threads));

        let dict = PyDict::new(py);
        let outlet_q = self.inner.outlet_streamflow_m3_s(&out.reach_outflow_m3_s);

        if is_grid {
            let (ny, nx) = self.grid_shape.unwrap();
            let active = self.active_indices.as_ref().unwrap();

            let make_2d_grid = |data: &[f64]| -> PyResult<Bound<'py, PyArray2<f64>>> {
                let mut buf = vec![f64::NAN; ny * nx];
                for (hru_i, &cell_idx) in active.iter().enumerate() {
                    buf[cell_idx] = data[hru_i];
                }
                let arr1 = PyArray1::from_vec(py, buf);
                arr1.reshape((ny, nx))
            };

            dict.set_item("outlet_streamflow_m3_s", outlet_q)?;
            dict.set_item("surface_runoff_mm", make_2d_grid(&out.hru_surface_runoff_mm)?)?;
            dict.set_item("overland_flow_mm", make_2d_grid(&out.hru_overland_flow_mm)?)?;
            dict.set_item("overland_storage_mm", make_2d_grid(&out.hru_overland_storage_mm)?)?;
            dict.set_item("et_mm", make_2d_grid(&out.hru_et_mm)?)?;
            dict.set_item("swe_mm", make_2d_grid(&out.hru_swe_mm)?)?;
            dict.set_item("soil_moisture", make_2d_grid(&out.hru_soil_moisture)?)?;
            dict.set_item("recharge_mm", make_2d_grid(&out.hru_recharge_mm)?)?;
            dict.set_item("mass_balance_error_m3", out.mass_balance.balance_error_m3)?;
            dict.set_item("external_inflow_m3", out.mass_balance.external_inflow_m3)?;
            dict.set_item("diversion_outflow_m3", out.mass_balance.diversion_outflow_m3)?;
            dict.set_item("deep_leakage_m3", out.mass_balance.deep_leakage_m3)?;
        } else {
            dict.set_item("outlet_streamflow_m3_s", outlet_q)?;
            dict.set_item("reach_outflows", out.reach_outflow_m3_s)?;
            dict.set_item("surface_runoff_mm", out.hru_surface_runoff_mm)?;
            dict.set_item("overland_flow_mm", out.hru_overland_flow_mm)?;
            dict.set_item("overland_storage_mm", out.hru_overland_storage_mm)?;
            dict.set_item("et_mm", out.hru_et_mm)?;
            dict.set_item("swe_mm", out.hru_swe_mm)?;
            dict.set_item("soil_moisture", out.hru_soil_moisture)?;
            dict.set_item("aquifer_head_m", out.aquifer_head_m)?;
            dict.set_item("mass_balance_error_m3", out.mass_balance.balance_error_m3)?;
            dict.set_item("external_inflow_m3", out.mass_balance.external_inflow_m3)?;
            dict.set_item("diversion_outflow_m3", out.mass_balance.diversion_outflow_m3)?;
            dict.set_item("deep_leakage_m3", out.mass_balance.deep_leakage_m3)?;
        }

        wrap_simulation_result(py, dict)
    }

    /// Run full simulation across 1D [T], 2D [T, N_hru], or 3D [T, ny, nx] NumPy arrays.
    /// Supports optional `timestamps` for exact day-of-year/diurnal physics and optional reach
    /// water-management controls (`reach_inflows`, `reach_diversions`, `reservoir_releases`).
    #[pyo3(signature = (precip_mm, temp_c, solar_rad=None, vapor_press=None, wind_speed=None, pet=None, months=None, return_grids=None, temp_min=None, temp_max=None, num_threads=None, timestamps=None, reach_inflows=None, reach_diversions=None, reservoir_releases=None))]
    #[allow(clippy::too_many_arguments)]
    fn run<'py>(
        &mut self,
        py: Python<'py>,
        precip_mm: &Bound<'py, PyAny>,
        temp_c: &Bound<'py, PyAny>,
        solar_rad: Option<&Bound<'py, PyAny>>,
        vapor_press: Option<&Bound<'py, PyAny>>,
        wind_speed: Option<&Bound<'py, PyAny>>,
        pet: Option<&Bound<'py, PyAny>>,
        months: Option<&Bound<'py, PyAny>>,
        return_grids: Option<bool>,
        temp_min: Option<&Bound<'py, PyAny>>,
        temp_max: Option<&Bound<'py, PyAny>>,
        num_threads: Option<usize>,
        timestamps: Option<&Bound<'py, PyAny>>,
        reach_inflows: Option<&Bound<'py, PyAny>>,
        reach_diversions: Option<&Bound<'py, PyAny>>,
        reservoir_releases: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let p_dyn = precip_mm.extract::<PyReadonlyArrayDyn<'py, f64>>()?;
        let t_dyn = temp_c.extract::<PyReadonlyArrayDyn<'py, f64>>()?;

        let p_shape = p_dyn.shape().to_vec();
        let t_shape = t_dyn.shape().to_vec();
        if p_shape.is_empty() || p_shape.len() > 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "precip_mm must be 1D, 2D, or 3D, got shape {p_shape:?}"
            )));
        }
        let n_steps = p_shape[0];
        let n_hrus = self.inner.hrus_params.len();

        validate_forcing_shape("precip_mm", &p_shape, n_steps, n_hrus, self.grid_shape)?;
        validate_forcing_shape("temp_c", &t_shape, n_steps, n_hrus, self.grid_shape)?;

        let rad_dyn = solar_rad.map(|a| a.extract::<PyReadonlyArrayDyn<'py, f64>>()).transpose()?;
        let vp_dyn = vapor_press.map(|a| a.extract::<PyReadonlyArrayDyn<'py, f64>>()).transpose()?;
        let ws_dyn = wind_speed.map(|a| a.extract::<PyReadonlyArrayDyn<'py, f64>>()).transpose()?;
        let pet_dyn = pet.map(|a| a.extract::<PyReadonlyArrayDyn<'py, f64>>()).transpose()?;
        let m_dyn = months.map(|a| a.extract::<PyReadonlyArrayDyn<'py, u8>>()).transpose()?;
        let tmin_dyn = temp_min.map(|a| a.extract::<PyReadonlyArrayDyn<'py, f64>>()).transpose()?;
        let tmax_dyn = temp_max.map(|a| a.extract::<PyReadonlyArrayDyn<'py, f64>>()).transpose()?;

        let rad_shape = rad_dyn.as_ref().map(|a| a.shape().to_vec());
        let vp_shape = vp_dyn.as_ref().map(|a| a.shape().to_vec());
        let ws_shape = ws_dyn.as_ref().map(|a| a.shape().to_vec());
        let pet_shape = pet_dyn.as_ref().map(|a| a.shape().to_vec());
        let m_shape = m_dyn.as_ref().map(|a| a.shape().to_vec());
        let tmin_shape = tmin_dyn.as_ref().map(|a| a.shape().to_vec());
        let tmax_shape = tmax_dyn.as_ref().map(|a| a.shape().to_vec());

        if let Some(ref sh) = rad_shape {
            validate_forcing_shape("solar_rad", sh, n_steps, n_hrus, self.grid_shape)?;
        }
        if let Some(ref sh) = vp_shape {
            validate_forcing_shape("vapor_press", sh, n_steps, n_hrus, self.grid_shape)?;
        }
        if let Some(ref sh) = ws_shape {
            validate_forcing_shape("wind_speed", sh, n_steps, n_hrus, self.grid_shape)?;
        }
        if let Some(ref sh) = pet_shape {
            validate_forcing_shape("pet", sh, n_steps, n_hrus, self.grid_shape)?;
        }
        if let Some(ref sh) = m_shape {
            validate_forcing_shape("months", sh, n_steps, n_hrus, self.grid_shape)?;
        }
        if let Some(ref sh) = tmin_shape {
            validate_forcing_shape("temp_min", sh, n_steps, n_hrus, self.grid_shape)?;
        }
        if let Some(ref sh) = tmax_shape {
            validate_forcing_shape("temp_max", sh, n_steps, n_hrus, self.grid_shape)?;
        }

        let p_cow = array_to_cow_f64(&p_dyn);
        let t_cow = array_to_cow_f64(&t_dyn);
        let rad_cow = rad_dyn.as_ref().map(array_to_cow_f64);
        let vp_cow = vp_dyn.as_ref().map(array_to_cow_f64);
        let ws_cow = ws_dyn.as_ref().map(array_to_cow_f64);
        let pet_cow = pet_dyn.as_ref().map(array_to_cow_f64);
        let m_cow = m_dyn.as_ref().map(array_to_cow_u8);
        let tmin_cow = tmin_dyn.as_ref().map(array_to_cow_f64);
        let tmax_cow = tmax_dyn.as_ref().map(array_to_cow_f64);

        let p_slice: &[f64] = &p_cow;
        let t_slice: &[f64] = &t_cow;
        let rad_slice: Option<&[f64]> = rad_cow.as_deref();
        let vp_slice: Option<&[f64]> = vp_cow.as_deref();
        let ws_slice: Option<&[f64]> = ws_cow.as_deref();
        let pet_slice: Option<&[f64]> = pet_cow.as_deref();
        let m_slice: Option<&[u8]> = m_cow.as_deref();
        let tmin_slice: Option<&[f64]> = tmin_cow.as_deref();
        let tmax_slice: Option<&[f64]> = tmax_cow.as_deref();

        let ts_cal = timestamps
            .map(|ts| parse_timestamps_py(py, ts, n_steps))
            .transpose()?;
        let n_reaches_pre = self.inner.reach_params.len();
        let r_inflows_vec = reach_inflows
            .map(|d| normalize_reach_series_py(py, d, n_steps, n_reaches_pre, "reach_inflows", 0.0))
            .transpose()?;
        let r_divs_vec = reach_diversions
            .map(|d| normalize_reach_series_py(py, d, n_steps, n_reaches_pre, "reach_diversions", 0.0))
            .transpose()?;
        let r_rels_vec = reservoir_releases
            .map(|d| {
                normalize_reach_series_py(
                    py,
                    d,
                    n_steps,
                    n_reaches_pre,
                    "reservoir_releases",
                    f64::NAN,
                )
            })
            .transpose()?;

        let p_layout = SliceLayout::from_shape(&p_shape);
        let t_layout = SliceLayout::from_shape(&t_shape);
        let rad_pair = rad_slice.zip(rad_shape.as_deref().map(SliceLayout::from_shape));
        let vp_pair = vp_slice.zip(vp_shape.as_deref().map(SliceLayout::from_shape));
        let ws_pair = ws_slice.zip(ws_shape.as_deref().map(SliceLayout::from_shape));
        let pet_pair = pet_slice.zip(pet_shape.as_deref().map(SliceLayout::from_shape));
        let m_pair = m_slice
            .zip(m_shape.as_deref().map(SliceLayout::from_shape))
            .or_else(|| ts_cal.as_ref().map(|(m, _, _)| (m.as_slice(), SliceLayout::Time1D)));
        let doy_slice: Option<&[f64]> = ts_cal.as_ref().map(|(_, d, _)| d.as_slice());
        let hod_slice: Option<&[f64]> = ts_cal.as_ref().map(|(_, _, h)| h.as_slice());
        let tmin_pair = tmin_slice.zip(tmin_shape.as_deref().map(SliceLayout::from_shape));
        let tmax_pair = tmax_slice.zip(tmax_shape.as_deref().map(SliceLayout::from_shape));

        let should_grids = self.grid_shape.is_some() && return_grids.unwrap_or(true);
        let active_indices_ref = self.active_indices.as_deref();
        let inner = &mut self.inner;
        let grid_shape_opt = self.grid_shape;
        let n_reaches = inner.reach_params.len();
        let r_inflows_pair = r_inflows_vec.as_deref().map(|s| (s, n_reaches));
        let r_divs_pair = r_divs_vec.as_deref().map(|s| (s, n_reaches));
        let r_rels_pair = r_rels_vec.as_deref().map(|s| (s, n_reaches));

        // Run in Rust releasing GIL, reading directly from zero-copy NumPy forcing views in parallel
        let (sim_out, grid_buffers, flat_flows) = py.allow_threads(|| {
            let sim_out = inner.run_with_view_threaded(n_steps, should_grids, num_threads, |t| {
                NumpyForcingView {
                    t,
                    active_indices: active_indices_ref,
                    p: (p_slice, p_layout),
                    temp: (t_slice, t_layout),
                    rad: rad_pair,
                    vp: vp_pair,
                    ws: ws_pair,
                    pet: pet_pair,
                    month: m_pair,
                    t_min: tmin_pair,
                    t_max: tmax_pair,
                    day_of_year: doy_slice,
                    hour_of_day: hod_slice,
                    reach_inflows: r_inflows_pair,
                    reach_diversions: r_divs_pair,
                    reservoir_releases: r_rels_pair,
                }
            });

            let grid_buffers = if let (Some((ny, nx)), true) = (grid_shape_opt, should_grids) {
                let n_cells = ny * nx;
                let active = active_indices_ref.unwrap();
                let scatter_3d = |data: &[Vec<f64>]| -> Vec<f64> {
                    let mut buf = vec![f64::NAN; n_steps * n_cells];
                    if n_steps * n_hrus >= 100_000 && effective_threads() > 1 {
                        buf.par_chunks_mut(n_cells).enumerate().for_each(|(step, chunk)| {
                            let row = &data[step];
                            for (hru_i, &cell_idx) in active.iter().enumerate() {
                                chunk[cell_idx] = row[hru_i];
                            }
                        });
                    } else {
                        for step in 0..n_steps {
                            let row = &data[step];
                            let base = step * n_cells;
                            for (hru_i, &cell_idx) in active.iter().enumerate() {
                                buf[base + cell_idx] = row[hru_i];
                            }
                        }
                    }
                    buf
                };
                with_thread_pool(num_threads, || {
                    let et = scatter_3d(&sim_out.hru_et_mm);
                    let sr = scatter_3d(&sim_out.hru_surface_runoff_mm);
                    let ov = scatter_3d(&sim_out.hru_overland_flow_mm);
                    let os = scatter_3d(&sim_out.hru_overland_storage_mm);
                    let sw = scatter_3d(&sim_out.hru_swe_mm);
                    let sm = scatter_3d(&sim_out.hru_soil_moisture);
                    let rc = scatter_3d(&sim_out.hru_recharge_mm);
                    let cf = if n_reaches == n_hrus {
                        Some(scatter_3d(&sim_out.streamflow_m3_s))
                    } else {
                        None
                    };
                    Some((et, sr, ov, os, sw, sm, rc, cf))
                })
            } else {
                None
            };

            let mut flat_flows = Vec::with_capacity(sim_out.streamflow_m3_s.len() * n_reaches);
            for row in &sim_out.streamflow_m3_s {
                flat_flows.extend_from_slice(row);
            }
            (sim_out, grid_buffers, flat_flows)
        });

        let dict = PyDict::new(py);
        let outlet_arr = PyArray1::from_vec(py, sim_out.outlet_flow_m3_s);
        let swe_arr = PyArray1::from_vec(py, sim_out.mean_swe_mm);
        let sm_arr = PyArray1::from_vec(py, sim_out.mean_soil_moisture);

        if let (Some((ny, nx)), Some((et, sr, ov, os, sw, sm, rc, cf))) = (grid_shape_opt, grid_buffers) {
            dict.set_item("et_mm", PyArray1::from_vec(py, et).reshape((n_steps, ny, nx))?)?;
            dict.set_item("surface_runoff_mm", PyArray1::from_vec(py, sr).reshape((n_steps, ny, nx))?)?;
            dict.set_item("overland_flow_mm", PyArray1::from_vec(py, ov).reshape((n_steps, ny, nx))?)?;
            dict.set_item("overland_storage_mm", PyArray1::from_vec(py, os).reshape((n_steps, ny, nx))?)?;
            dict.set_item("swe_mm", PyArray1::from_vec(py, sw).reshape((n_steps, ny, nx))?)?;
            dict.set_item("soil_moisture", PyArray1::from_vec(py, sm).reshape((n_steps, ny, nx))?)?;
            dict.set_item("recharge_mm", PyArray1::from_vec(py, rc).reshape((n_steps, ny, nx))?)?;
            if let Some(cell_q) = cf {
                dict.set_item(
                    "cell_streamflow_m3_s",
                    PyArray1::from_vec(py, cell_q).reshape((n_steps, ny, nx))?,
                )?;
            }
        }

        let flow_arr_1d = PyArray1::from_vec(py, flat_flows);
        let flow_arr_2d = flow_arr_1d.reshape((n_steps, n_reaches))?;

        dict.set_item("streamflow_m3_s", outlet_arr)?;
        dict.set_item("reach_streamflow_m3_s", flow_arr_2d)?;
        dict.set_item("mean_swe_mm", swe_arr)?;
        dict.set_item("mean_soil_moisture", sm_arr)?;
        dict.set_item("cumulative_balance_error_m3", sim_out.cumulative_balance_error_m3)?;
        dict.set_item("external_inflow_m3", sim_out.external_inflow_m3)?;
        dict.set_item("diversion_outflow_m3", sim_out.diversion_outflow_m3)?;
        dict.set_item("deep_leakage_m3", sim_out.deep_leakage_m3)?;

        wrap_simulation_result(py, dict)
    }

    /// Execute a batch/ensemble of parameter sets in parallel across Rust Rayon threads.
    /// Shares zero-copy read-only forcing arrays across all ensemble members and leaves `self` unmodified.
    #[pyo3(signature = (param_sets, precip_mm, temp_c, solar_rad=None, vapor_press=None, wind_speed=None, pet=None, months=None, temp_min=None, temp_max=None, num_threads=None, timestamps=None, reach_inflows=None, reach_diversions=None, reservoir_releases=None))]
    #[allow(clippy::too_many_arguments)]
    fn run_batch<'py>(
        &self,
        py: Python<'py>,
        param_sets: &Bound<'py, PyList>,
        precip_mm: &Bound<'py, PyAny>,
        temp_c: &Bound<'py, PyAny>,
        solar_rad: Option<&Bound<'py, PyAny>>,
        vapor_press: Option<&Bound<'py, PyAny>>,
        wind_speed: Option<&Bound<'py, PyAny>>,
        pet: Option<&Bound<'py, PyAny>>,
        months: Option<&Bound<'py, PyAny>>,
        temp_min: Option<&Bound<'py, PyAny>>,
        temp_max: Option<&Bound<'py, PyAny>>,
        num_threads: Option<usize>,
        timestamps: Option<&Bound<'py, PyAny>>,
        reach_inflows: Option<&Bound<'py, PyAny>>,
        reach_diversions: Option<&Bound<'py, PyAny>>,
        reservoir_releases: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mut parsed_sets: Vec<Vec<(String, f64)>> = Vec::with_capacity(param_sets.len());
        for (idx, item) in param_sets.iter().enumerate() {
            let d = item.downcast::<PyDict>().map_err(|_| {
                pyo3::exceptions::PyTypeError::new_err(format!(
                    "param_sets[{idx}] must be a dict mapping parameter names to floats"
                ))
            })?;
            let mut pairs = Vec::with_capacity(d.len());
            for (k, v) in d.iter() {
                let key: String = k.extract()?;
                let val: f64 = v.extract()?;
                if !val.is_finite() {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "param_sets[{idx}]['{key}'] must be finite, got {val}"
                    )));
                }
                pairs.push((key, val));
            }
            parsed_sets.push(pairs);
        }

        let p_dyn = precip_mm.extract::<PyReadonlyArrayDyn<'py, f64>>()?;
        let t_dyn = temp_c.extract::<PyReadonlyArrayDyn<'py, f64>>()?;
        let p_shape = p_dyn.shape().to_vec();
        let t_shape = t_dyn.shape().to_vec();
        if p_shape.is_empty() || p_shape.len() > 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "precip_mm must be 1D, 2D, or 3D, got shape {p_shape:?}"
            )));
        }
        let n_steps = p_shape[0];
        let n_hrus = self.inner.hrus_params.len();
        let n_reaches = self.inner.reach_params.len();
        let n_batch = parsed_sets.len();

        validate_forcing_shape("precip_mm", &p_shape, n_steps, n_hrus, self.grid_shape)?;
        validate_forcing_shape("temp_c", &t_shape, n_steps, n_hrus, self.grid_shape)?;

        let rad_dyn = solar_rad.map(|a| a.extract::<PyReadonlyArrayDyn<'py, f64>>()).transpose()?;
        let vp_dyn = vapor_press.map(|a| a.extract::<PyReadonlyArrayDyn<'py, f64>>()).transpose()?;
        let ws_dyn = wind_speed.map(|a| a.extract::<PyReadonlyArrayDyn<'py, f64>>()).transpose()?;
        let pet_dyn = pet.map(|a| a.extract::<PyReadonlyArrayDyn<'py, f64>>()).transpose()?;
        let m_dyn = months.map(|a| a.extract::<PyReadonlyArrayDyn<'py, u8>>()).transpose()?;
        let tmin_dyn = temp_min.map(|a| a.extract::<PyReadonlyArrayDyn<'py, f64>>()).transpose()?;
        let tmax_dyn = temp_max.map(|a| a.extract::<PyReadonlyArrayDyn<'py, f64>>()).transpose()?;

        let rad_shape = rad_dyn.as_ref().map(|a| a.shape().to_vec());
        let vp_shape = vp_dyn.as_ref().map(|a| a.shape().to_vec());
        let ws_shape = ws_dyn.as_ref().map(|a| a.shape().to_vec());
        let pet_shape = pet_dyn.as_ref().map(|a| a.shape().to_vec());
        let m_shape = m_dyn.as_ref().map(|a| a.shape().to_vec());
        let tmin_shape = tmin_dyn.as_ref().map(|a| a.shape().to_vec());
        let tmax_shape = tmax_dyn.as_ref().map(|a| a.shape().to_vec());

        if let Some(ref sh) = rad_shape {
            validate_forcing_shape("solar_rad", sh, n_steps, n_hrus, self.grid_shape)?;
        }
        if let Some(ref sh) = vp_shape {
            validate_forcing_shape("vapor_press", sh, n_steps, n_hrus, self.grid_shape)?;
        }
        if let Some(ref sh) = ws_shape {
            validate_forcing_shape("wind_speed", sh, n_steps, n_hrus, self.grid_shape)?;
        }
        if let Some(ref sh) = pet_shape {
            validate_forcing_shape("pet", sh, n_steps, n_hrus, self.grid_shape)?;
        }
        if let Some(ref sh) = m_shape {
            validate_forcing_shape("months", sh, n_steps, n_hrus, self.grid_shape)?;
        }
        if let Some(ref sh) = tmin_shape {
            validate_forcing_shape("temp_min", sh, n_steps, n_hrus, self.grid_shape)?;
        }
        if let Some(ref sh) = tmax_shape {
            validate_forcing_shape("temp_max", sh, n_steps, n_hrus, self.grid_shape)?;
        }

        let p_cow = array_to_cow_f64(&p_dyn);
        let t_cow = array_to_cow_f64(&t_dyn);
        let rad_cow = rad_dyn.as_ref().map(array_to_cow_f64);
        let vp_cow = vp_dyn.as_ref().map(array_to_cow_f64);
        let ws_cow = ws_dyn.as_ref().map(array_to_cow_f64);
        let pet_cow = pet_dyn.as_ref().map(array_to_cow_f64);
        let m_cow = m_dyn.as_ref().map(array_to_cow_u8);
        let tmin_cow = tmin_dyn.as_ref().map(array_to_cow_f64);
        let tmax_cow = tmax_dyn.as_ref().map(array_to_cow_f64);

        let p_slice: &[f64] = &p_cow;
        let t_slice: &[f64] = &t_cow;
        let rad_slice: Option<&[f64]> = rad_cow.as_deref();
        let vp_slice: Option<&[f64]> = vp_cow.as_deref();
        let ws_slice: Option<&[f64]> = ws_cow.as_deref();
        let pet_slice: Option<&[f64]> = pet_cow.as_deref();
        let m_slice: Option<&[u8]> = m_cow.as_deref();
        let tmin_slice: Option<&[f64]> = tmin_cow.as_deref();
        let tmax_slice: Option<&[f64]> = tmax_cow.as_deref();

        let ts_cal = timestamps
            .map(|ts| parse_timestamps_py(py, ts, n_steps))
            .transpose()?;
        let r_inflows_vec = reach_inflows
            .map(|d| normalize_reach_series_py(py, d, n_steps, n_reaches, "reach_inflows", 0.0))
            .transpose()?;
        let r_divs_vec = reach_diversions
            .map(|d| normalize_reach_series_py(py, d, n_steps, n_reaches, "reach_diversions", 0.0))
            .transpose()?;
        let r_rels_vec = reservoir_releases
            .map(|d| {
                normalize_reach_series_py(py, d, n_steps, n_reaches, "reservoir_releases", f64::NAN)
            })
            .transpose()?;

        let p_layout = SliceLayout::from_shape(&p_shape);
        let t_layout = SliceLayout::from_shape(&t_shape);
        let rad_pair = rad_slice.zip(rad_shape.as_deref().map(SliceLayout::from_shape));
        let vp_pair = vp_slice.zip(vp_shape.as_deref().map(SliceLayout::from_shape));
        let ws_pair = ws_slice.zip(ws_shape.as_deref().map(SliceLayout::from_shape));
        let pet_pair = pet_slice.zip(pet_shape.as_deref().map(SliceLayout::from_shape));
        let m_pair = m_slice
            .zip(m_shape.as_deref().map(SliceLayout::from_shape))
            .or_else(|| ts_cal.as_ref().map(|(m, _, _)| (m.as_slice(), SliceLayout::Time1D)));
        let doy_slice: Option<&[f64]> = ts_cal.as_ref().map(|(_, d, _)| d.as_slice());
        let hod_slice: Option<&[f64]> = ts_cal.as_ref().map(|(_, _, h)| h.as_slice());
        let tmin_pair = tmin_slice.zip(tmin_shape.as_deref().map(SliceLayout::from_shape));
        let tmax_pair = tmax_slice.zip(tmax_shape.as_deref().map(SliceLayout::from_shape));
        let r_inflows_pair = r_inflows_vec.as_deref().map(|s| (s, n_reaches));
        let r_divs_pair = r_divs_vec.as_deref().map(|s| (s, n_reaches));
        let r_rels_pair = r_rels_vec.as_deref().map(|s| (s, n_reaches));

        let active_indices_ref = self.active_indices.as_deref();
        let template = &self.inner;

        let batch_results: Result<Vec<_>, String> = py.allow_threads(|| {
            with_thread_pool(num_threads, || {
                let pool_threads = effective_threads();
                // Maximize cache locality: when batch >= cores, run each member sequentially on its core;
                // when batch < cores, allow Rayon work-stealing inside the same pool across HRUs.
                let inner_threads = if n_batch >= pool_threads {
                    Some(1)
                } else {
                    Some(pool_threads)
                };

                let run_member =
                    |worker_model: &mut DripModel,
                     pset: &Vec<(String, f64)>|
                     -> Result<drip_hydrology::SimulationOutput, String> {
                        worker_model.reset_from_template(template);
                        for (k, v) in pset {
                            worker_model.set_param(k, *v)?;
                        }
                        Ok(worker_model.run_with_view_threaded(
                            n_steps,
                            false,
                            inner_threads,
                            |t| NumpyForcingView {
                                t,
                                active_indices: active_indices_ref,
                                p: (p_slice, p_layout),
                                temp: (t_slice, t_layout),
                                rad: rad_pair,
                                vp: vp_pair,
                                ws: ws_pair,
                                pet: pet_pair,
                                month: m_pair,
                                t_min: tmin_pair,
                                t_max: tmax_pair,
                                day_of_year: doy_slice,
                                hour_of_day: hod_slice,
                                reach_inflows: r_inflows_pair,
                                reach_diversions: r_divs_pair,
                                reservoir_releases: r_rels_pair,
                            },
                        ))
                    };

                if pool_threads > 1 && n_batch > 1 {
                    parsed_sets
                        .par_iter()
                        .map_init(|| template.clone(), run_member)
                        .collect()
                } else {
                    let mut worker_model = template.clone();
                    parsed_sets
                        .iter()
                        .map(|pset| run_member(&mut worker_model, pset))
                        .collect()
                }
            })
        });

        let results = batch_results.map_err(|e| {
            if e.starts_with("Index ") {
                pyo3::exceptions::PyIndexError::new_err(e)
            } else if e.starts_with("Unknown ") {
                pyo3::exceptions::PyKeyError::new_err(e)
            } else {
                pyo3::exceptions::PyValueError::new_err(e)
            }
        })?;

        let mut flat_outlet = Vec::with_capacity(n_batch * n_steps);
        let mut flat_reach = Vec::with_capacity(n_batch * n_steps * n_reaches);
        let mut flat_swe = Vec::with_capacity(n_batch * n_steps);
        let mut flat_sm = Vec::with_capacity(n_batch * n_steps);
        let mut bal_err = Vec::with_capacity(n_batch);

        for out in results {
            flat_outlet.extend_from_slice(&out.outlet_flow_m3_s);
            for row in &out.streamflow_m3_s {
                flat_reach.extend_from_slice(row);
            }
            flat_swe.extend_from_slice(&out.mean_swe_mm);
            flat_sm.extend_from_slice(&out.mean_soil_moisture);
            bal_err.push(out.cumulative_balance_error_m3);
        }

        let dict = PyDict::new(py);
        dict.set_item(
            "streamflow_m3_s",
            PyArray1::from_vec(py, flat_outlet).reshape((n_batch, n_steps))?,
        )?;
        dict.set_item(
            "reach_streamflow_m3_s",
            PyArray1::from_vec(py, flat_reach).reshape((n_batch, n_steps, n_reaches))?,
        )?;
        dict.set_item(
            "mean_swe_mm",
            PyArray1::from_vec(py, flat_swe).reshape((n_batch, n_steps))?,
        )?;
        dict.set_item(
            "mean_soil_moisture",
            PyArray1::from_vec(py, flat_sm).reshape((n_batch, n_steps))?,
        )?;
        dict.set_item("cumulative_balance_error_m3", PyArray1::from_vec(py, bal_err))?;
        wrap_simulation_result(py, dict)
    }

    #[getter]
    fn streamflow(&self) -> Vec<f64> {
        self.inner.reach_fluxes.iter().map(|f| f.outflow_m3_s).collect()
    }

    #[getter]
    fn swe(&self) -> Vec<f64> {
        self.inner.hrus_state.iter().map(|s| s.swe_mm).collect()
    }

    #[getter]
    fn soil_moisture(&self) -> Vec<f64> {
        let mut out = Vec::new();
        for hru in &self.inner.hrus_state {
            out.extend(&hru.soil_moisture_fraction);
        }
        out
    }

    /// Reset internal states to snapshotted initial conditions for fresh simulation runs
    fn reset(&mut self) {
        self.inner.reset();
    }

    /// Deep-copy the model (for concurrent multi-worker calibration or scenario evaluation)
    #[pyo3(name = "clone")]
    fn py_clone(&self) -> Self {
        self.clone()
    }

    /// Unified parameter setter supporting scalars, 1D HRU arrays, 2D grids, and vector parameters.
    /// Supports both `idx=i` and legacy `<param>_<i>` suffix indexing.
    #[pyo3(signature = (name, val, idx=None))]
    fn set_param<'py>(&mut self, name: &str, val: &Bound<'py, PyAny>, idx: Option<usize>) -> PyResult<()> {
        // 1. Scalar float/int
        if let Ok(scalar) = val.extract::<f64>() {
            let full_name: Cow<'_, str> = match idx {
                Some(i) => Cow::Owned(format!("{name}_{i}")),
                None => Cow::Borrowed(name),
            };
            return self.inner.set_param(&full_name, scalar).map_err(|e| {
                if e.starts_with("Index ") {
                    pyo3::exceptions::PyIndexError::new_err(e)
                } else if e.starts_with("Unknown ") {
                    pyo3::exceptions::PyKeyError::new_err(e)
                } else {
                    pyo3::exceptions::PyValueError::new_err(e)
                }
            });
        }

        // 2. 2D NumPy grid [ny, nx]
        if let Ok(grid) = val.extract::<PyReadonlyArray2<'py, f64>>() {
            return self.set_param_grid(name, grid);
        }

        // 3. 1D NumPy array or Python sequence (disambiguate vector params vs per-HRU scalar arrays via schema)
        let values: Vec<f64> = if let Ok(arr1) = val.extract::<PyReadonlyArray1<'py, f64>>() {
            match arr1.as_slice() {
                Ok(s) => s.to_vec(),
                Err(_) => arr1.as_array().iter().copied().collect(),
            }
        } else if let Ok(seq) = val.extract::<Vec<f64>>() {
            seq
        } else {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "Parameter '{name}' value must be a float, 1D array/list, or 2D grid"
            )));
        };

        if is_vector_param_name(name) {
            return self.inner.set_array_param(name, values, idx).map_err(|e| {
                if e.starts_with("Index ") {
                    pyo3::exceptions::PyIndexError::new_err(e)
                } else if e.starts_with("Unknown ") {
                    pyo3::exceptions::PyKeyError::new_err(e)
                } else {
                    pyo3::exceptions::PyValueError::new_err(e)
                }
            });
        }

        // Otherwise treat 1D sequence as per-HRU spatial scalar values
        if values.len() != self.inner.hrus_params.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Array length mismatch for '{name}': expected {} HRUs, got {}",
                self.inner.hrus_params.len(),
                values.len()
            )));
        }
        for (hru_i, &v) in values.iter().enumerate() {
            if !v.is_finite() {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Parameter array '{name}' contains non-finite value at index {hru_i}"
                )));
            }
            if let Some(hru) = self.inner.hrus_params.get_mut(hru_i) {
                if !hru.set_scalar_param(name, v) {
                    return Err(pyo3::exceptions::PyKeyError::new_err(format!(
                        "Unknown HRU parameter: {name}"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Set a 2D parameter grid [ny, nx] across active grid cells
    fn set_param_grid<'py>(&mut self, name: &str, grid: PyReadonlyArray2<'py, f64>) -> PyResult<()> {
        let (ny, nx) = self.grid_shape.ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("Model was not created as a grid model")
        })?;
        let shape = grid.shape();
        if shape[0] != ny || shape[1] != nx {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Grid shape mismatch: expected ({ny}, {nx}), got ({}, {})",
                shape[0], shape[1]
            )));
        }
        let slice = array2_to_cow_f64(&grid);
        let active = self.active_indices.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("Missing active cell indices")
        })?;

        for (hru_i, &cell_idx) in active.iter().enumerate() {
            let val = slice[cell_idx];
            if !val.is_nan() {
                if !val.is_finite() {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "Parameter grid '{name}' contains infinite value"
                    )));
                }
                if let Some(hru) = self.inner.hrus_params.get_mut(hru_i) {
                    if !hru.set_scalar_param(name, val) {
                        return Err(pyo3::exceptions::PyKeyError::new_err(format!(
                            "Unknown HRU parameter: {name}"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// Set a 1D parameter array [N_hru] across HRUs
    fn set_param_array<'py>(&mut self, name: &str, arr: PyReadonlyArray1<'py, f64>) -> PyResult<()> {
        let slice: Cow<'_, [f64]> = match arr.as_slice() {
            Ok(s) => Cow::Borrowed(s),
            Err(_) => Cow::Owned(arr.as_array().iter().copied().collect()),
        };
        if slice.len() != self.inner.hrus_params.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Array length mismatch: expected {}, got {}",
                self.inner.hrus_params.len(),
                slice.len()
            )));
        }
        for (hru_i, &val) in slice.iter().enumerate() {
            if !val.is_finite() {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Parameter array '{name}' contains non-finite value at index {hru_i}"
                )));
            }
            if let Some(hru) = self.inner.hrus_params.get_mut(hru_i) {
                if !hru.set_scalar_param(name, val) {
                    return Err(pyo3::exceptions::PyKeyError::new_err(format!(
                        "Unknown HRU parameter: {name}"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Set a vector parameter (e.g. soil layers, root fractions, monthly phenology, reservoir tables)
    #[pyo3(signature = (name, values, idx=None))]
    fn set_array_param(&mut self, name: &str, values: Vec<f64>, idx: Option<usize>) -> PyResult<()> {
        self.inner
            .set_array_param(name, values, idx)
            .map_err(pyo3::exceptions::PyKeyError::new_err)
    }

    /// Set multiple parameters from a Python dictionary (supports scalars, 1D/2D arrays, and vectors)
    fn set_params<'py>(&mut self, params: &Bound<'py, PyDict>) -> PyResult<()> {
        for (k, v) in params.iter() {
            let key: String = k.extract()?;
            self.set_param(&key, &v, None)?;
        }
        Ok(())
    }

    /// Set 12 monthly LAI values for an HRU
    fn set_monthly_lai(&mut self, hru_idx: usize, lai_values: Vec<f64>) -> PyResult<()> {
        self.inner
            .set_array_param("monthly_lai", lai_values, Some(hru_idx))
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    /// Set 12 monthly albedo values for an HRU
    fn set_monthly_albedo(&mut self, hru_idx: usize, albedo_values: Vec<f64>) -> PyResult<()> {
        self.inner
            .set_array_param("monthly_albedo", albedo_values, Some(hru_idx))
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    /// Get a specific HRU parameter value by index and name
    fn get_hru_param(&self, hru_idx: usize, name: &str) -> PyResult<f64> {
        let hru = self.inner.hrus_params.get(hru_idx).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!("Invalid HRU index: {hru_idx}"))
        })?;
        hru.get_scalar_param(name).ok_or_else(|| {
            pyo3::exceptions::PyKeyError::new_err(format!("Unknown HRU parameter: {name}"))
        })
    }

    /// Get dictionary of all current scalar model parameter values (from HRU/Aquifer/Reach 0)
    fn get_params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        if let Some(hru) = self.inner.hrus_params.first() {
            macro_rules! set_hru_f64 {
                ($field:ident, $pname:expr, $comp:expr, $desc:expr, $unit:expr, $min:expr, $max:expr, $def:expr) => {
                    dict.set_item($pname, hru.$field)?;
                };
            }
            for_each_hru_f64_param!(set_hru_f64);
            macro_rules! set_hru_bool {
                ($field:ident, $pname:expr, $comp:expr, $desc:expr, $unit:expr, $min:expr, $max:expr, $def:expr) => {
                    dict.set_item($pname, hru.$field)?;
                };
            }
            for_each_hru_bool_param!(set_hru_bool);
        }
        if let Some(aq) = self.inner.aquifer_params.first() {
            macro_rules! set_aq_f64 {
                ($field:ident, $pname:expr, $comp:expr, $desc:expr, $unit:expr, $min:expr, $max:expr, $def:expr) => {
                    dict.set_item($pname, aq.$field)?;
                };
            }
            for_each_aquifer_param!(set_aq_f64);
        }
        if let Some(r) = self.inner.reach_params.first() {
            macro_rules! set_r_f64 {
                ($field:ident, $pname:expr, $comp:expr, $desc:expr, $unit:expr, $min:expr, $max:expr, $def:expr) => {
                    dict.set_item($pname, r.$field)?;
                };
            }
            for_each_reach_f64_param!(set_r_f64);
            dict.set_item("lag_steps", r.lag_steps)?;
        }
        Ok(dict)
    }

    fn state_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("Serialization error: {e}"))
        })
    }

    fn set_state_json(&mut self, json_str: &str) -> PyResult<()> {
        let mut loaded: DripModel = serde_json::from_str(json_str).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("Deserialization error: {e}"))
        })?;
        loaded
            .normalize_and_validate()
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Invalid model state: {e}")))?;
        let active_matches = self
            .active_indices
            .as_ref()
            .map(|idx| idx.len() == loaded.hrus_params.len())
            .unwrap_or(false);
        if !active_matches {
            self.grid_shape = None;
            self.active_mask = None;
            self.active_indices = None;
        }
        self.inner = loaded;
        Ok(())
    }

    fn __getnewargs__<'py>(&self, py: Python<'py>) -> Bound<'py, PyTuple> {
        PyTuple::empty(py)
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let payload = SerializablePyModel {
            schema_version: SCHEMA_VERSION,
            inner: self.inner.clone(),
            grid_shape: self.grid_shape,
            active_mask: self.active_mask.clone(),
            active_indices: self.active_indices.clone(),
        };
        let bytes = serde_json::to_vec(&payload).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("Model pickle error: {e}"))
        })?;
        Ok(PyBytes::new(py, &bytes))
    }

    fn __setstate__(&mut self, state: &Bound<'_, PyBytes>) -> PyResult<()> {
        let mut loaded: SerializablePyModel = serde_json::from_slice(state.as_bytes()).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("Model unpickle error: {e}"))
        })?;
        if loaded.schema_version == 0 || loaded.schema_version > SCHEMA_VERSION {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Unsupported pickled model schema_version {} (supported: 1..={SCHEMA_VERSION})",
                loaded.schema_version
            )));
        }
        loaded
            .inner
            .normalize_and_validate()
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Invalid pickled model: {e}")))?;

        if let Some((ny, nx)) = loaded.grid_shape {
            let n_total = ny
                .checked_mul(nx)
                .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("Grid dimensions overflow"))?;
            if n_total > MAX_GRID_CELLS {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Pickled grid dimensions exceed maximum allowed cells",
                ));
            }
            if let Some(ref mask) = loaded.active_mask {
                if mask.len() != n_total {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "Pickled active_mask length does not match grid_shape",
                    ));
                }
            }
            if let Some(ref indices) = loaded.active_indices {
                if indices.len() != loaded.inner.hrus_params.len()
                    || indices.iter().any(|&idx| idx >= n_total)
                {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "Pickled active_indices invalid for grid_shape",
                    ));
                }
            }
        }

        self.inner = loaded.inner;
        self.grid_shape = loaded.grid_shape;
        self.active_mask = loaded.active_mask;
        self.active_indices = loaded.active_indices;
        Ok(())
    }
}

#[cfg(feature = "diff")]
#[pyclass(name = "NeuralTrainer", module = "drip._drip")]
pub struct PyNeuralTrainer {
    inner: DiffTrainer,
}

#[cfg(feature = "diff")]
#[pymethods]
impl PyNeuralTrainer {
    #[new]
    #[pyo3(signature = (
        subbasin_areas_m2,
        subbasin_to_reach,
        downstream_reaches,
        in_features,
        bounds_min,
        bounds_max,
        reach_lengths_m = None,
        reach_slopes = None,
        dt_seconds = 86400.0,
        config = None,
    ))]
    fn new(
        subbasin_areas_m2: Vec<f32>,
        subbasin_to_reach: Vec<usize>,
        downstream_reaches: Vec<Option<usize>>,
        in_features: usize,
        bounds_min: Vec<f32>,
        bounds_max: Vec<f32>,
        reach_lengths_m: Option<Vec<f32>>,
        reach_slopes: Option<Vec<f32>>,
        dt_seconds: f64,
        config: Option<PyModelConfig>,
    ) -> PyResult<Self> {
        let n_reach = downstream_reaches.len();
        let hru_to_reach = subbasin_to_reach.into_iter().map(|r| (r, 1.0)).collect();
        let network = ReachNetwork::new(downstream_reaches, hru_to_reach)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e))?;

        let lengths = reach_lengths_m.unwrap_or_else(|| vec![5000.0f32; n_reach]);
        let slopes = reach_slopes.unwrap_or_else(|| vec![0.001f32; n_reach]);

        let dev = Device::Cpu;
        let model_config = config.map(|c| c.inner).unwrap_or_default();
        let model = DiffDripModel::new(model_config, network, &subbasin_areas_m2, &lengths, &slopes, dt_seconds, &dev)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("Candle model init error: {e}")))?;

        let trainer = DiffTrainer::new(model, in_features, &bounds_min, &bounds_max, &dev)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("Trainer init error: {e}")))?;

        Ok(Self { inner: trainer })
    }

    /// Train neural parameter network using AdamW in pure Rust, releasing the GIL.
    #[pyo3(signature = (attributes, precip_mm, temp_c, gauge_indices, gauge_observations, gauge_weights, epochs=100, lr=0.03))]
    fn train<'py>(
        &mut self,
        py: Python<'py>,
        attributes: PyReadonlyArray2<'py, f32>,
        precip_mm: PyReadonlyArray2<'py, f32>,
        temp_c: PyReadonlyArray2<'py, f32>,
        gauge_indices: Vec<usize>,
        gauge_observations: Vec<PyReadonlyArray1<'py, f32>>,
        gauge_weights: Vec<f32>,
        epochs: usize,
        lr: f64,
    ) -> PyResult<Vec<f32>> {
        let dev = self.inner.device.clone();

        let attr_shape = attributes.shape();
        let p_shape = precip_mm.shape();
        let t_shape = temp_c.shape();
        if p_shape != t_shape {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "precip_mm shape {p_shape:?} must match temp_c shape {t_shape:?}"
            )));
        }
        if attr_shape[0] != p_shape[1] {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "attributes HRU count {} must match precip_mm HRU count {}",
                attr_shape[0], p_shape[1]
            )));
        }
        if gauge_indices.len() != gauge_observations.len() || gauge_indices.len() != gauge_weights.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "gauge_indices ({}), gauge_observations ({}), and gauge_weights ({}) must have equal lengths",
                gauge_indices.len(),
                gauge_observations.len(),
                gauge_weights.len()
            )));
        }
        let n_reach = self.inner.model.network.downstream.len();
        for &r_idx in &gauge_indices {
            if r_idx >= n_reach {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Gauge reach index {r_idx} out of bounds ({n_reach} reaches)"
                )));
            }
        }
        let attr_slice: Cow<'_, [f32]> = match attributes.as_slice() {
            Ok(s) => Cow::Borrowed(s),
            Err(_) => Cow::Owned(attributes.as_array().iter().copied().collect()),
        };
        let p_slice: Cow<'_, [f32]> = match precip_mm.as_slice() {
            Ok(s) => Cow::Borrowed(s),
            Err(_) => Cow::Owned(precip_mm.as_array().iter().copied().collect()),
        };
        let t_slice: Cow<'_, [f32]> = match temp_c.as_slice() {
            Ok(s) => Cow::Borrowed(s),
            Err(_) => Cow::Owned(temp_c.as_array().iter().copied().collect()),
        };
        let attr_t = Tensor::from_slice(&attr_slice, (attr_shape[0], attr_shape[1]), &dev)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Tensor error: {e}")))?;
        let p_t = Tensor::from_slice(&p_slice, (p_shape[0], p_shape[1]), &dev)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Tensor error: {e}")))?;
        let t_t = Tensor::from_slice(&t_slice, (t_shape[0], t_shape[1]), &dev)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Tensor error: {e}")))?;

        let mut obs_tensors = Vec::with_capacity(gauge_observations.len());
        for (i, obs_arr) in gauge_observations.iter().enumerate() {
            let obs_slice: Cow<'_, [f32]> = match obs_arr.as_slice() {
                Ok(s) => Cow::Borrowed(s),
                Err(_) => Cow::Owned(obs_arr.as_array().iter().copied().collect()),
            };
            if obs_slice.len() != p_shape[0] {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "gauge_observations[{i}] length {} does not match timestep count {}",
                    obs_slice.len(),
                    p_shape[0]
                )));
            }
            let t = Tensor::from_slice(&obs_slice, obs_slice.len(), &dev)
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Tensor error: {e}")))?;
            obs_tensors.push(t);
        }

        let history = py.allow_threads(|| {
            self.inner.train_multi_gauge(
                &attr_t,
                &p_t,
                &t_t,
                &gauge_indices,
                &obs_tensors,
                &gauge_weights,
                epochs,
                lr,
            )
        }).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("Training error: {e}")))?;

        Ok(history)
    }

    /// Predict bounded physical parameters from subbasin static attributes
    fn predict_parameters<'py>(
        &self,
        py: Python<'py>,
        attributes: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let dev = &self.inner.device;
        let attr_shape = attributes.shape();
        let attr_slice: Cow<'_, [f32]> = match attributes.as_slice() {
            Ok(s) => Cow::Borrowed(s),
            Err(_) => Cow::Owned(attributes.as_array().iter().copied().collect()),
        };
        let attr_t = Tensor::from_slice(&attr_slice, (attr_shape[0], attr_shape[1]), dev)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Tensor error: {e}")))?;

        let params_t = py
            .allow_threads(|| self.inner.predict_parameters(&attr_t))
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("Inference error: {e}")))?;

        let shape = params_t.shape().dims();
        let flat_vec = params_t.flatten_all()
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("Flatten error: {e}")))?
            .to_vec1::<f32>()
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("Conversion error: {e}")))?;

        let py_arr1 = PyArray1::from_vec(py, flat_vec);
        py_arr1.reshape((shape[0], shape[1]))
    }

    /// Forward simulate reach discharge with current neural network parameters
    fn simulate<'py>(
        &self,
        py: Python<'py>,
        attributes: PyReadonlyArray2<'py, f32>,
        precip_mm: PyReadonlyArray2<'py, f32>,
        temp_c: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let dev = &self.inner.device;
        let attr_shape = attributes.shape();
        let attr_slice: Cow<'_, [f32]> = match attributes.as_slice() {
            Ok(s) => Cow::Borrowed(s),
            Err(_) => Cow::Owned(attributes.as_array().iter().copied().collect()),
        };
        let attr_t = Tensor::from_slice(&attr_slice, (attr_shape[0], attr_shape[1]), dev)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Tensor error: {e}")))?;

        let p_shape = precip_mm.shape();
        let p_slice: Cow<'_, [f32]> = match precip_mm.as_slice() {
            Ok(s) => Cow::Borrowed(s),
            Err(_) => Cow::Owned(precip_mm.as_array().iter().copied().collect()),
        };
        let p_t = Tensor::from_slice(&p_slice, (p_shape[0], p_shape[1]), dev)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Tensor error: {e}")))?;

        let t_shape = temp_c.shape();
        let t_slice: Cow<'_, [f32]> = match temp_c.as_slice() {
            Ok(s) => Cow::Borrowed(s),
            Err(_) => Cow::Owned(temp_c.as_array().iter().copied().collect()),
        };
        let t_t = Tensor::from_slice(&t_slice, (t_shape[0], t_shape[1]), dev)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Tensor error: {e}")))?;

        let flows = py.allow_threads(|| {
            let params_t = self.inner.predict_parameters(&attr_t)?;
            self.inner.model.forward(&p_t, &t_t, &params_t)
        }).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("Simulation error: {e}")))?;

        let shape = flows.shape().dims();
        let flat_vec = flows.flatten_all()
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("Flatten error: {e}")))?
            .to_vec1::<f32>()
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("Conversion error: {e}")))?;

        let py_arr1 = PyArray1::from_vec(py, flat_vec);
        py_arr1.reshape((shape[0], shape[1]))
    }

    /// Names of the 8 bounded parameter slots predicted by the neural network
    #[getter]
    fn parameter_names(&self) -> Vec<String> {
        self.inner.parameter_names()
    }
}

/// Return JSON model schema
#[pyfunction(name = "schema")]
fn get_schema() -> String {
    export_catalog_json()
}

/// Return list of all valid HRU parameter names from the core schema
#[pyfunction(name = "valid_hru_params")]
fn get_valid_hru_params() -> Vec<&'static str> {
    valid_hru_param_names()
}

/// Set default process-wide thread count for Rust parallel simulation (`None` or `0` restores auto).
#[pyfunction(name = "set_num_threads", signature = (num_threads=None))]
fn py_set_num_threads(num_threads: Option<usize>) {
    set_num_threads(num_threads);
}

/// Get the currently active default thread count for Rust parallel simulation.
#[pyfunction(name = "get_num_threads")]
fn py_get_num_threads() -> usize {
    get_num_threads()
}

/// Detect available parallelism honoring `DRIP_NUM_THREADS`, `RAYON_NUM_THREADS`, and OS affinity.
#[pyfunction(name = "available_threads")]
fn py_available_threads() -> usize {
    available_threads()
}

#[pymodule]
fn _drip(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("HAS_DIFF", cfg!(feature = "diff"))?;
    m.add("SCHEMA_VERSION", SCHEMA_VERSION)?;
    m.add_class::<PyModelConfig>()?;
    m.add_class::<PyModel>()?;
    #[cfg(feature = "diff")]
    m.add_class::<PyNeuralTrainer>()?;
    m.add_function(wrap_pyfunction!(get_schema, m)?)?;
    m.add_function(wrap_pyfunction!(get_valid_hru_params, m)?)?;
    m.add_function(wrap_pyfunction!(py_set_num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(py_get_num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(py_available_threads, m)?)?;
    Ok(())
}

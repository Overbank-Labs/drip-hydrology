use candle_core::{Device, Tensor};
use drip_core::diff::{DiffDripModel, DiffTrainer};
use drip_core::{
    export_catalog_json, valid_hru_param_names, AquiferParams, AquiferState, BaseflowOption,
    CanopyOption, DripModel, EtOption, Forcing, GroundwaterOption, HruParams, HruState,
    InfiltrationOption, LateralConnection, LateralGwOption, ModelConfig, ModelPreset,
    PercolationOption, RainSnowOption, ReachNetwork, ReachParams, ReachState, RoutingOption,
    SnowOption, StreamAquiferOption, TransformOption,
};
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn,
    PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;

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

#[pyclass(name = "ModelConfig")]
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
}

#[pyclass(name = "Model")]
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

    /// Create a single-catchment model initialized with standard literature defaults for a preset
    #[staticmethod]
    fn from_preset(preset: &str) -> PyResult<Self> {
        let p = parse_preset(preset)?;
        Ok(Self {
            inner: DripModel::from_preset(p),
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
    ) -> PyResult<Self> {
        let n_hrus = subbasin_areas_m2.len();
        let n_reaches = downstream_reaches.len();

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

        for &area in &subbasin_areas_m2 {
            let mut hru_p = HruParams::default();
            hru_p.area_m2 = area;
            hrus_params.push(hru_p);
            hrus_state.push(HruState::default());

            let mut aq_p = AquiferParams::default();
            aq_p.area_m2 = area;
            aquifer_params.push(aq_p);
            aquifer_state.push(AquiferState::default());
        }

        let mut reach_params = Vec::with_capacity(n_reaches);
        let mut reach_state = Vec::with_capacity(n_reaches);

        for i in 0..n_reaches {
            let mut rp = ReachParams::default();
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
            reach_state.push(ReachState::default());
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
    ) -> PyResult<Self> {
        let (ny, nx) = shape;
        let n_total = ny * nx;
        let cell_area = dx_m * dy_m;

        let mask_slice = mask.as_ref().map(|m| m.as_slice()).transpose()?;
        let (active_mask, active_indices) = if let Some(m_s) = mask_slice {
            if m_s.len() != n_total {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Mask size {} does not match grid dimensions ({} x {} = {})",
                    m_s.len(), ny, nx, n_total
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

        let elev_s = elevation_m.as_ref().map(|a| a.as_slice()).transpose()?;
        let slope_s = slope.as_ref().map(|a| a.as_slice()).transpose()?;
        let fl_s = flow_length_m.as_ref().map(|a| a.as_slice()).transpose()?;
        let man_s = overland_manning_n.as_ref().map(|a| a.as_slice()).transpose()?;

        let mut hrus_params = Vec::with_capacity(n_active);
        let mut hrus_state = Vec::with_capacity(n_active);
        let mut aquifer_params = Vec::with_capacity(n_active);
        let mut aquifer_state = Vec::with_capacity(n_active);

        let default_fl = (dx_m * dy_m).sqrt();

        for &cell_idx in &active_indices {
            let mut hp = HruParams::default();
            hp.area_m2 = cell_area;
            if let Some(s) = elev_s {
                hp.elevation_m = s[cell_idx];
            }
            if let Some(s) = slope_s {
                hp.slope = s[cell_idx].max(1e-5);
            }
            if let Some(s) = fl_s {
                hp.flow_length_m = s[cell_idx].max(1.0);
            } else {
                hp.flow_length_m = default_fl;
            }
            if let Some(s) = man_s {
                hp.overland_manning_n = s[cell_idx].clamp(0.005, 1.0);
            }

            hrus_params.push(hp);
            hrus_state.push(HruState::default());

            let mut ap = AquiferParams::default();
            ap.area_m2 = cell_area;
            aquifer_params.push(ap);
            aquifer_state.push(AquiferState::default());
        }

        let (mut network, reach_params, reach_state) = if let Some(ds_reaches) = downstream_reaches {
            let n_reaches = ds_reaches.len();
            let hru_to_reach = if let Some(c2r) = cell_to_reach {
                c2r.into_iter().map(|r| (r, 1.0)).collect()
            } else {
                (0..n_active).map(|i| (i.min(n_reaches - 1), 1.0)).collect()
            };
            let net = ReachNetwork::new(ds_reaches, hru_to_reach)
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(e))?;

            let mut rp_vec = Vec::with_capacity(n_reaches);
            let mut rs_vec = Vec::with_capacity(n_reaches);
            for i in 0..n_reaches {
                let mut rp = ReachParams::default();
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
                rs_vec.push(ReachState::default());
            }
            (net, rp_vec, rs_vec)
        } else {
            let net = ReachNetwork::single_reach(n_active);
            let mut rp = ReachParams::default();
            rp.connected_aquifer_idx = Some(0);
            (net, vec![rp], vec![ReachState::default()])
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

    /// Single timestep step. Accepts scalar floats or 2D [ny, nx] grids for gridded models.
    #[pyo3(signature = (precip_mm, temp_c, solar_rad=None, vapor_press=None, wind_speed=None, pet=None, month=None))]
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
    ) -> PyResult<Bound<'py, PyDict>> {
        let (out, is_grid) = if let (Ok(p_val), Ok(t_val)) = (precip_mm.extract::<f64>(), temp_c.extract::<f64>()) {
            let s_rad = solar_rad.and_then(|a| a.extract::<f64>().ok()).unwrap_or(200.0);
            let vp = vapor_press.and_then(|a| a.extract::<f64>().ok()).unwrap_or(1.2);
            let ws = wind_speed.and_then(|a| a.extract::<f64>().ok()).unwrap_or(2.0);
            let p_et = pet.and_then(|a| a.extract::<f64>().ok());

            let f = Forcing {
                precip_mm: p_val,
                temp_c: t_val,
                temp_min_c: t_val - 5.0,
                temp_max_c: t_val + 5.0,
                solar_rad_w_m2: s_rad,
                vapor_pressure_kpa: vp,
                wind_speed_m_s: ws,
                pet_mm: p_et,
                month,
            };

            if let Some((_ny, _nx)) = self.grid_shape {
                let n_active = self.active_indices.as_ref().map(|a| a.len()).unwrap_or(self.inner.hrus_params.len());
                (self.inner.step(&vec![f; n_active]), true)
            } else {
                (self.inner.step(&[f]), false)
            }
        } else {
            let p_dyn = precip_mm.extract::<PyReadonlyArrayDyn<'py, f64>>()?;
            let t_dyn = temp_c.extract::<PyReadonlyArrayDyn<'py, f64>>()?;
            let p_slice = p_dyn.as_slice()?;
            let t_slice = t_dyn.as_slice()?;

            let n_hrus = self.inner.hrus_params.len();
            let mut step_forcings = Vec::with_capacity(n_hrus);

            for hru_i in 0..n_hrus {
                let cell_idx = self.active_indices.as_ref().map(|idx| idx[hru_i]).unwrap_or(hru_i);
                let p = if p_slice.len() == 1 { p_slice[0] } else { p_slice[cell_idx] };
                let t = if t_slice.len() == 1 { t_slice[0] } else { t_slice[cell_idx] };

                step_forcings.push(Forcing {
                    precip_mm: p,
                    temp_c: t,
                    temp_min_c: t - 5.0,
                    temp_max_c: t + 5.0,
                    solar_rad_w_m2: 200.0,
                    vapor_pressure_kpa: 1.2,
                    wind_speed_m_s: 2.0,
                    pet_mm: None,
                    month,
                });
            }

            (self.inner.step(&step_forcings), self.grid_shape.is_some())
        };

        let dict = PyDict::new(py);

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

            dict.set_item("outlet_streamflow_m3_s", out.reach_outflow_m3_s.last().copied().unwrap_or(0.0))?;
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
            dict.set_item("outlet_streamflow_m3_s", out.reach_outflow_m3_s.last().copied().unwrap_or(0.0))?;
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

        Ok(dict)
    }

    /// Run full simulation across 1D [T], 2D [T, N_hru], or 3D [T, ny, nx] NumPy arrays
    #[pyo3(signature = (precip_mm, temp_c, solar_rad=None, vapor_press=None, wind_speed=None, pet=None, months=None, return_grids=None))]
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
    ) -> PyResult<Bound<'py, PyDict>> {
        let p_dyn = precip_mm.extract::<PyReadonlyArrayDyn<'py, f64>>()?;
        let t_dyn = temp_c.extract::<PyReadonlyArrayDyn<'py, f64>>()?;

        let p_shape = p_dyn.shape().to_vec();
        let t_shape = t_dyn.shape().to_vec();
        let n_steps = p_shape[0];

        if t_shape[0] != n_steps {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Precipitation and temperature arrays must have equal length along timestep dimension",
            ));
        }

        let rad_dyn = solar_rad.map(|a| a.extract::<PyReadonlyArrayDyn<'py, f64>>()).transpose()?;
        let vp_dyn = vapor_press.map(|a| a.extract::<PyReadonlyArrayDyn<'py, f64>>()).transpose()?;
        let ws_dyn = wind_speed.map(|a| a.extract::<PyReadonlyArrayDyn<'py, f64>>()).transpose()?;
        let pet_dyn = pet.map(|a| a.extract::<PyReadonlyArrayDyn<'py, f64>>()).transpose()?;
        let m_dyn = months.map(|a| a.extract::<PyReadonlyArrayDyn<'py, u8>>()).transpose()?;

        let rad_shape = rad_dyn.as_ref().map(|a| a.shape().to_vec());
        let vp_shape = vp_dyn.as_ref().map(|a| a.shape().to_vec());
        let ws_shape = ws_dyn.as_ref().map(|a| a.shape().to_vec());
        let pet_shape = pet_dyn.as_ref().map(|a| a.shape().to_vec());
        let m_shape = m_dyn.as_ref().map(|a| a.shape().to_vec());

        let p_slice = p_dyn.as_slice()?;
        let t_slice = t_dyn.as_slice()?;
        let rad_slice = rad_dyn.as_ref().map(|a| a.as_slice()).transpose()?;
        let vp_slice = vp_dyn.as_ref().map(|a| a.as_slice()).transpose()?;
        let ws_slice = ws_dyn.as_ref().map(|a| a.as_slice()).transpose()?;
        let pet_slice = pet_dyn.as_ref().map(|a| a.as_slice()).transpose()?;
        let m_slice = m_dyn.as_ref().map(|a| a.as_slice()).transpose()?;

        let is_spatial = p_shape.len() >= 2 || t_shape.len() >= 2;
        let n_hrus = self.inner.hrus_params.len();
        let should_grids = self.grid_shape.is_some() && return_grids.unwrap_or(true);
        let active_indices_ref = self.active_indices.as_deref();
        let inner = &mut self.inner;

        let idx_val = |shape: &[usize], t: usize, hru_i: usize, cell_idx: usize| -> usize {
            match shape.len() {
                1 => t,
                2 => t * shape[1] + hru_i,
                3 => t * (shape[1] * shape[2]) + cell_idx,
                _ => 0,
            }
        };

        // Run in Rust releasing GIL and reading zero-copy NumPy slices per step
        let sim_out = py.allow_threads(|| {
            inner.run_with_options(n_steps, should_grids, |t, step_f| {
                step_f.clear();
                if !is_spatial {
                    let p = p_slice[t];
                    let temp = t_slice[t];
                    let s_rad = rad_slice.map(|s| s[t]).unwrap_or(200.0);
                    let vp = vp_slice.map(|s| s[t]).unwrap_or(1.2);
                    let ws = ws_slice.map(|s| s[t]).unwrap_or(2.0);
                    let p_et = pet_slice.map(|s| s[t]);
                    let mo = m_slice.map(|s| s[t]);

                    step_f.push(Forcing {
                        precip_mm: p,
                        temp_c: temp,
                        temp_min_c: temp - 4.0,
                        temp_max_c: temp + 4.0,
                        solar_rad_w_m2: s_rad,
                        vapor_pressure_kpa: vp,
                        wind_speed_m_s: ws,
                        pet_mm: p_et,
                        month: mo,
                    });
                } else {
                    for hru_i in 0..n_hrus {
                        let cell_idx = active_indices_ref.map(|idx| idx[hru_i]).unwrap_or(hru_i);
                        let p = p_slice[idx_val(&p_shape, t, hru_i, cell_idx)];
                        let temp = t_slice[idx_val(&t_shape, t, hru_i, cell_idx)];
                        let s_rad = rad_slice
                            .zip(rad_shape.as_deref())
                            .map(|(s, sh)| s[idx_val(sh, t, hru_i, cell_idx)])
                            .unwrap_or(200.0);
                        let vp = vp_slice
                            .zip(vp_shape.as_deref())
                            .map(|(s, sh)| s[idx_val(sh, t, hru_i, cell_idx)])
                            .unwrap_or(1.2);
                        let ws = ws_slice
                            .zip(ws_shape.as_deref())
                            .map(|(s, sh)| s[idx_val(sh, t, hru_i, cell_idx)])
                            .unwrap_or(2.0);
                        let p_et = pet_slice
                            .zip(pet_shape.as_deref())
                            .map(|(s, sh)| s[idx_val(sh, t, hru_i, cell_idx)]);
                        let mo = m_slice
                            .zip(m_shape.as_deref())
                            .map(|(s, sh)| s[idx_val(sh, t, hru_i, cell_idx)]);

                        step_f.push(Forcing {
                            precip_mm: p,
                            temp_c: temp,
                            temp_min_c: temp - 4.0,
                            temp_max_c: temp + 4.0,
                            solar_rad_w_m2: s_rad,
                            vapor_pressure_kpa: vp,
                            wind_speed_m_s: ws,
                            pet_mm: p_et,
                            month: mo,
                        });
                    }
                }
            })
        });

        let dict = PyDict::new(py);
        let outlet_arr = PyArray1::from_vec(py, sim_out.outlet_flow_m3_s);
        let swe_arr = PyArray1::from_vec(py, sim_out.mean_swe_mm);
        let sm_arr = PyArray1::from_vec(py, sim_out.mean_soil_moisture);

        if let Some((ny, nx)) = self.grid_shape {
            let n_cells = ny * nx;
            let active = self.active_indices.as_ref().unwrap();

            if should_grids {
                let make_3d_grid = |data: &[Vec<f64>]| -> PyResult<Bound<'py, PyAny>> {
                    let mut buf = vec![f64::NAN; n_steps * n_cells];
                    for step in 0..n_steps {
                        for (hru_i, &cell_idx) in active.iter().enumerate() {
                            buf[step * n_cells + cell_idx] = data[step][hru_i];
                        }
                    }
                    let arr1 = PyArray1::from_vec(py, buf);
                    let reshaped = arr1.reshape((n_steps, ny, nx))?;
                    Ok(reshaped.into_any())
                };

                dict.set_item("et_mm", make_3d_grid(&sim_out.hru_et_mm)?)?;
                dict.set_item("surface_runoff_mm", make_3d_grid(&sim_out.hru_surface_runoff_mm)?)?;
                dict.set_item("overland_flow_mm", make_3d_grid(&sim_out.hru_overland_flow_mm)?)?;
                dict.set_item("overland_storage_mm", make_3d_grid(&sim_out.hru_overland_storage_mm)?)?;
                dict.set_item("swe_mm", make_3d_grid(&sim_out.hru_swe_mm)?)?;
                dict.set_item("soil_moisture", make_3d_grid(&sim_out.hru_soil_moisture)?)?;
                dict.set_item("recharge_mm", make_3d_grid(&sim_out.hru_recharge_mm)?)?;

                if self.inner.reach_params.len() == n_hrus {
                    dict.set_item("cell_streamflow_m3_s", make_3d_grid(&sim_out.streamflow_m3_s)?)?;
                }
            }
        }

        let n_reaches = self.inner.reach_params.len();
        let mut flat_flows = Vec::with_capacity(sim_out.streamflow_m3_s.len() * n_reaches);
        for row in &sim_out.streamflow_m3_s {
            flat_flows.extend_from_slice(row);
        }
        let flow_arr_1d = PyArray1::from_vec(py, flat_flows);
        let flow_arr_2d = flow_arr_1d.reshape((sim_out.streamflow_m3_s.len(), n_reaches))?;

        dict.set_item("streamflow_m3_s", outlet_arr)?;
        dict.set_item("reach_streamflow_m3_s", flow_arr_2d)?;
        dict.set_item("mean_swe_mm", swe_arr)?;
        dict.set_item("mean_soil_moisture", sm_arr)?;
        dict.set_item("cumulative_balance_error_m3", sim_out.cumulative_balance_error_m3)?;
        dict.set_item("external_inflow_m3", sim_out.external_inflow_m3)?;
        dict.set_item("diversion_outflow_m3", sim_out.diversion_outflow_m3)?;
        dict.set_item("deep_leakage_m3", sim_out.deep_leakage_m3)?;

        Ok(dict)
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

    /// Set a model parameter by name (supports indexed subbasin/reach names, e.g. "canopy_max_storage_mm_0")
    fn set_param(&mut self, name: &str, val: f64) -> PyResult<()> {
        self.inner
            .set_param(name, val)
            .map_err(pyo3::exceptions::PyKeyError::new_err)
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
        let slice = grid.as_slice()?;
        let active = self.active_indices.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("Missing active cell indices")
        })?;

        for (hru_i, &cell_idx) in active.iter().enumerate() {
            let val = slice[cell_idx];
            if !val.is_nan() {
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
        let slice = arr.as_slice()?;
        if slice.len() != self.inner.hrus_params.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Array length mismatch: expected {}, got {}",
                self.inner.hrus_params.len(),
                slice.len()
            )));
        }
        for (hru_i, &val) in slice.iter().enumerate() {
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

    /// Set multiple parameters from a Python dictionary
    fn set_params(&mut self, params: &Bound<'_, PyDict>) -> PyResult<()> {
        for (k, v) in params.iter() {
            let key: String = k.extract()?;
            let val: f64 = v.extract()?;
            self.set_param(&key, val)?;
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

    /// Get dictionary of current model parameter values
    fn get_params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        if let Some(hru) = self.inner.hrus_params.first() {
            dict.set_item("area_m2", hru.area_m2)?;
            dict.set_item("canopy_max_storage_mm", hru.canopy_max_storage_mm)?;
            dict.set_item("vic_b_infilt", hru.vic_b_infilt)?;
            dict.set_item("green_ampt_ksat_mm_h", hru.green_ampt_ksat_mm_h)?;
            dict.set_item("linear_interflow_k", hru.linear_interflow_k)?;
            dict.set_item("arno_d1", hru.arno_d1)?;
            dict.set_item("arno_d2", hru.arno_d2)?;
            dict.set_item("arno_d3", hru.arno_d3)?;
            dict.set_item("arno_d4", hru.arno_d4)?;
            dict.set_item("snow_melt_factor_mm_c_d", hru.snow_melt_factor_mm_c_d)?;
        }
        if let Some(aq) = self.inner.aquifer_params.first() {
            dict.set_item("baseflow_k", aq.baseflow_k)?;
            dict.set_item("karst_exchange_k", aq.karst_exchange_k)?;
            dict.set_item("karst_conduit_k", aq.karst_conduit_k)?;
        }
        if let Some(r) = self.inner.reach_params.first() {
            dict.set_item("bed_conductance_m2_s", r.bed_conductance_m2_s)?;
            dict.set_item("manning_n", r.manning_n)?;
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
        let loaded: DripModel = serde_json::from_str(json_str).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("Deserialization error: {e}"))
        })?;
        self.inner = loaded;
        Ok(())
    }
}

#[pyclass(name = "NeuralTrainer")]
pub struct PyNeuralTrainer {
    inner: DiffTrainer,
}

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
        let attr_t = Tensor::from_slice(attributes.as_slice()?, (attr_shape[0], attr_shape[1]), &dev)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Tensor error: {e}")))?;

        let p_shape = precip_mm.shape();
        let p_t = Tensor::from_slice(precip_mm.as_slice()?, (p_shape[0], p_shape[1]), &dev)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Tensor error: {e}")))?;

        let t_shape = temp_c.shape();
        let t_t = Tensor::from_slice(temp_c.as_slice()?, (t_shape[0], t_shape[1]), &dev)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Tensor error: {e}")))?;

        let mut obs_tensors = Vec::with_capacity(gauge_observations.len());
        for obs_arr in &gauge_observations {
            let obs_slice = obs_arr.as_slice()?;
            let t = Tensor::from_slice(obs_slice, obs_slice.len(), &dev)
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
        let attr_t = Tensor::from_slice(attributes.as_slice()?, (attr_shape[0], attr_shape[1]), dev)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Tensor error: {e}")))?;

        let params_t = self.inner.predict_parameters(&attr_t)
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
        let attr_t = Tensor::from_slice(attributes.as_slice()?, (attr_shape[0], attr_shape[1]), dev)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Tensor error: {e}")))?;

        let p_shape = precip_mm.shape();
        let p_t = Tensor::from_slice(precip_mm.as_slice()?, (p_shape[0], p_shape[1]), dev)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Tensor error: {e}")))?;

        let t_shape = temp_c.shape();
        let t_t = Tensor::from_slice(temp_c.as_slice()?, (t_shape[0], t_shape[1]), dev)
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

#[pymodule]
fn _drip(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyModelConfig>()?;
    m.add_class::<PyModel>()?;
    m.add_class::<PyNeuralTrainer>()?;
    m.add_function(wrap_pyfunction!(get_schema, m)?)?;
    m.add_function(wrap_pyfunction!(get_valid_hru_params, m)?)?;
    Ok(())
}

use candle_core::{Device, Tensor};
use drip_core::diff::{DiffDripModel, DiffTrainer};
use drip_core::{
    export_catalog_json, AquiferFluxes, AquiferParams, AquiferState, BaseflowOption, CanopyOption,
    DripModel, EtOption, Forcing, GroundwaterOption, HruFluxes, HruParams, HruState,
    InfiltrationOption, LateralConnection, LateralGwOption, ModelConfig, PercolationOption,
    RainSnowOption, ReachFluxes, ReachNetwork, ReachParams, ReachState, RoutingOption, SnowOption,
    StreamAquiferOption,
};
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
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
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!("Invalid canopy option: {s}"))),
    }
}

/// Parse string into SnowOption
fn parse_snow(s: &str) -> PyResult<SnowOption> {
    match s.to_lowercase().as_str() {
        "temp_index" => Ok(SnowOption::TempIndex),
        "temp_index_rad" => Ok(SnowOption::TempIndexRad),
        "energy_balance_2layer" => Ok(SnowOption::EnergyBalance2Layer),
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
        "richards_1d_finite_vol" => Ok(InfiltrationOption::Richards1DFiniteVol),
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!("Invalid infiltration option: {s}"))),
    }
}

/// Parse string into PercolationOption
fn parse_percolation(s: &str) -> PyResult<PercolationOption> {
    match s.to_lowercase().as_str() {
        "brooks_corey" => Ok(PercolationOption::BrooksCorey),
        "van_genuchten" => Ok(PercolationOption::VanGenuchten),
        "linear_bucket" => Ok(PercolationOption::LinearBucket),
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!("Invalid percolation option: {s}"))),
    }
}

/// Parse string into BaseflowOption
fn parse_baseflow(s: &str) -> PyResult<BaseflowOption> {
    match s.to_lowercase().as_str() {
        "arno" => Ok(BaseflowOption::Arno),
        "topmodel" => Ok(BaseflowOption::Topmodel),
        "linear_reservoir" => Ok(BaseflowOption::LinearReservoir),
        "power_law" => Ok(BaseflowOption::PowerLaw),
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
            groundwater: parse_groundwater(groundwater)?,
            lateral_gw: parse_lateral_gw(lateral_gw)?,
            stream_aquifer: parse_stream_aquifer(stream_aquifer)?,
            routing: parse_routing(routing)?,
            dt_seconds,
        };
        Ok(Self { inner })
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
pub struct PyModel {
    pub inner: DripModel,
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
        Ok(Self { inner: model })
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
    ) -> PyResult<Self> {
        let n_hrus = subbasin_areas_m2.len();
        let n_reaches = downstream_reaches.len();

        let hru_to_reach = subbasin_to_reach
            .into_iter()
            .map(|r_idx| (r_idx, 1.0))
            .collect();

        let network = ReachNetwork::new(downstream_reaches, hru_to_reach)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e))?;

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

        Ok(Self { inner: model })
    }

    /// Single timestep step
    #[pyo3(signature = (precip_mm, temp_c, solar_rad=200.0, vapor_press=1.2, wind_speed=2.0, pet=None))]
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        precip_mm: f64,
        temp_c: f64,
        solar_rad: f64,
        vapor_press: f64,
        wind_speed: f64,
        pet: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let f = Forcing {
            precip_mm,
            temp_c,
            temp_min_c: temp_c - 5.0,
            temp_max_c: temp_c + 5.0,
            solar_rad_w_m2: solar_rad,
            vapor_pressure_kpa: vapor_press,
            wind_speed_m_s: wind_speed,
            pet_mm: pet,
        };

        let out = self.inner.step(&[f]);
        let dict = PyDict::new(py);

        dict.set_item("outlet_streamflow_m3_s", out.reach_outflow_m3_s.last().copied().unwrap_or(0.0))?;
        dict.set_item("reach_outflows", out.reach_outflow_m3_s)?;
        dict.set_item("surface_runoff_mm", out.hru_surface_runoff_mm)?;
        dict.set_item("et_mm", out.hru_et_mm)?;
        dict.set_item("swe_mm", out.hru_swe_mm)?;
        dict.set_item("aquifer_head_m", out.aquifer_head_m)?;
        dict.set_item("mass_balance_error_m3", out.mass_balance.balance_error_m3)?;

        Ok(dict)
    }

    /// Run full simulation across 1D NumPy arrays (precip, temp) releasing Python GIL
    #[pyo3(signature = (precip_mm, temp_c, solar_rad=None, vapor_press=None, wind_speed=None, pet=None))]
    fn run<'py>(
        &mut self,
        py: Python<'py>,
        precip_mm: PyReadonlyArray1<'py, f64>,
        temp_c: PyReadonlyArray1<'py, f64>,
        solar_rad: Option<PyReadonlyArray1<'py, f64>>,
        vapor_press: Option<PyReadonlyArray1<'py, f64>>,
        wind_speed: Option<PyReadonlyArray1<'py, f64>>,
        pet: Option<PyReadonlyArray1<'py, f64>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let p_slice = precip_mm.as_slice()?;
        let t_slice = temp_c.as_slice()?;
        let n_steps = p_slice.len();

        if t_slice.len() != n_steps {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Precipitation and temperature arrays must have equal length",
            ));
        }

        let rad_slice = solar_rad.as_ref().map(|a| a.as_slice()).transpose()?;
        let vp_slice = vapor_press.as_ref().map(|a| a.as_slice()).transpose()?;
        let ws_slice = wind_speed.as_ref().map(|a| a.as_slice()).transpose()?;
        let pet_slice = pet.as_ref().map(|a| a.as_slice()).transpose()?;

        // Build forcing series
        let mut time_forcings = Vec::with_capacity(n_steps);
        for t in 0..n_steps {
            let p = p_slice[t];
            let temp = t_slice[t];
            let s_rad = rad_slice.map(|s| s[t]).unwrap_or(200.0);
            let vp = vp_slice.map(|s| s[t]).unwrap_or(1.2);
            let ws = ws_slice.map(|s| s[t]).unwrap_or(2.0);
            let p_et = pet_slice.map(|s| s[t]);

            let f = Forcing {
                precip_mm: p,
                temp_c: temp,
                temp_min_c: temp - 4.0,
                temp_max_c: temp + 4.0,
                solar_rad_w_m2: s_rad,
                vapor_pressure_kpa: vp,
                wind_speed_m_s: ws,
                pet_mm: p_et,
            };
            time_forcings.push(vec![f]);
        }

        // Run in Rust releasing GIL
        let sim_out = py.allow_threads(|| self.inner.run(&time_forcings));

        let dict = PyDict::new(py);
        let outlet_arr = PyArray1::from_vec(py, sim_out.outlet_flow_m3_s);
        let swe_arr = PyArray1::from_vec(py, sim_out.mean_swe_mm);
        let sm_arr = PyArray1::from_vec(py, sim_out.mean_soil_moisture);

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

    /// Reset internal states to default initial conditions for fresh simulation runs
    fn reset(&mut self) {
        let n_hru = self.inner.hrus_params.len();
        let n_aq = self.inner.aquifer_params.len();
        let n_reach = self.inner.reach_params.len();

        self.inner.hrus_state = vec![HruState::default(); n_hru];
        self.inner.aquifer_state = vec![AquiferState::default(); n_aq];
        self.inner.reach_state = vec![ReachState::default(); n_reach];
        self.inner.hrus_fluxes = vec![HruFluxes::default(); n_hru];
        self.inner.aquifer_fluxes = vec![AquiferFluxes::default(); n_aq];
        self.inner.reach_fluxes = vec![ReachFluxes::default(); n_reach];
    }

    /// Set a model parameter by name (supports indexed subbasin/reach names, e.g. "canopy_max_storage_mm_0")
    fn set_param(&mut self, name: &str, val: f64) -> PyResult<()> {
        let (base_name, target_idx) = if let Some(pos) = name.rfind('_') {
            let suffix = &name[pos + 1..];
            if let Ok(idx) = suffix.parse::<usize>() {
                (&name[..pos], Some(idx))
            } else {
                (name, None)
            }
        } else {
            (name, None)
        };

        match base_name {
            "area_m2" => {
                if let Some(i) = target_idx {
                    if let Some(hru) = self.inner.hrus_params.get_mut(i) { hru.area_m2 = val; }
                    if let Some(aq) = self.inner.aquifer_params.get_mut(i) { aq.area_m2 = val; }
                } else {
                    for hru in &mut self.inner.hrus_params { hru.area_m2 = val; }
                    for aq in &mut self.inner.aquifer_params { aq.area_m2 = val; }
                }
            }
            "initial_gw_storage_mm" => {
                if let Some(i) = target_idx {
                    if let Some(aq) = self.inner.aquifer_state.get_mut(i) {
                        aq.storage_mm = val;
                        aq.deep_storage_mm = val * 0.5;
                    }
                } else {
                    for aq in &mut self.inner.aquifer_state {
                        aq.storage_mm = val;
                        aq.deep_storage_mm = val * 0.5;
                    }
                }
            }
            "reach_length_m" => {
                if let Some(i) = target_idx {
                    if let Some(r) = self.inner.reach_params.get_mut(i) { r.length_m = val; }
                } else {
                    for r in &mut self.inner.reach_params { r.length_m = val; }
                }
            }
            "reach_width_m" => {
                if let Some(i) = target_idx {
                    if let Some(r) = self.inner.reach_params.get_mut(i) { r.bottom_width_m = val; }
                } else {
                    for r in &mut self.inner.reach_params { r.bottom_width_m = val; }
                }
            }
            "reach_slope" => {
                if let Some(i) = target_idx {
                    if let Some(r) = self.inner.reach_params.get_mut(i) { r.slope = val; }
                } else {
                    for r in &mut self.inner.reach_params { r.slope = val; }
                }
            }
            "canopy_max_storage_mm" => {
                if let Some(i) = target_idx {
                    if let Some(hru) = self.inner.hrus_params.get_mut(i) { hru.canopy_max_storage_mm = val; }
                } else {
                    for hru in &mut self.inner.hrus_params { hru.canopy_max_storage_mm = val; }
                }
            }
            "vic_b_infilt" => {
                if let Some(i) = target_idx {
                    if let Some(hru) = self.inner.hrus_params.get_mut(i) { hru.vic_b_infilt = val; }
                } else {
                    for hru in &mut self.inner.hrus_params { hru.vic_b_infilt = val; }
                }
            }
            "green_ampt_ksat_mm_h" => {
                if let Some(i) = target_idx {
                    if let Some(hru) = self.inner.hrus_params.get_mut(i) { hru.green_ampt_ksat_mm_h = val; }
                } else {
                    for hru in &mut self.inner.hrus_params { hru.green_ampt_ksat_mm_h = val; }
                }
            }
            "linear_interflow_k" => {
                if let Some(i) = target_idx {
                    if let Some(hru) = self.inner.hrus_params.get_mut(i) { hru.linear_interflow_k = val; }
                } else {
                    for hru in &mut self.inner.hrus_params { hru.linear_interflow_k = val; }
                }
            }
            "arno_d1" => {
                if let Some(i) = target_idx {
                    if let Some(hru) = self.inner.hrus_params.get_mut(i) { hru.arno_d1 = val; }
                } else {
                    for hru in &mut self.inner.hrus_params { hru.arno_d1 = val; }
                }
            }
            "arno_d2" => {
                if let Some(i) = target_idx {
                    if let Some(hru) = self.inner.hrus_params.get_mut(i) { hru.arno_d2 = val; }
                } else {
                    for hru in &mut self.inner.hrus_params { hru.arno_d2 = val; }
                }
            }
            "arno_d3" => {
                if let Some(i) = target_idx {
                    if let Some(hru) = self.inner.hrus_params.get_mut(i) { hru.arno_d3 = val; }
                } else {
                    for hru in &mut self.inner.hrus_params { hru.arno_d3 = val; }
                }
            }
            "arno_d4" => {
                if let Some(i) = target_idx {
                    if let Some(hru) = self.inner.hrus_params.get_mut(i) { hru.arno_d4 = val; }
                } else {
                    for hru in &mut self.inner.hrus_params { hru.arno_d4 = val; }
                }
            }
            "snow_melt_factor_mm_c_d" => {
                if let Some(i) = target_idx {
                    if let Some(hru) = self.inner.hrus_params.get_mut(i) { hru.snow_melt_factor_mm_c_d = val; }
                } else {
                    for hru in &mut self.inner.hrus_params { hru.snow_melt_factor_mm_c_d = val; }
                }
            }
            "baseflow_k" => {
                if let Some(i) = target_idx {
                    if let Some(aq) = self.inner.aquifer_params.get_mut(i) { aq.baseflow_k = val; }
                } else {
                    for aq in &mut self.inner.aquifer_params { aq.baseflow_k = val; }
                }
            }
            "karst_exchange_k" => {
                if let Some(i) = target_idx {
                    if let Some(aq) = self.inner.aquifer_params.get_mut(i) { aq.karst_exchange_k = val; }
                } else {
                    for aq in &mut self.inner.aquifer_params { aq.karst_exchange_k = val; }
                }
            }
            "karst_conduit_k" => {
                if let Some(i) = target_idx {
                    if let Some(aq) = self.inner.aquifer_params.get_mut(i) { aq.karst_conduit_k = val; }
                } else {
                    for aq in &mut self.inner.aquifer_params { aq.karst_conduit_k = val; }
                }
            }
            "bed_conductance_m2_s" => {
                if let Some(i) = target_idx {
                    if let Some(r) = self.inner.reach_params.get_mut(i) { r.bed_conductance_m2_s = val; }
                } else {
                    for r in &mut self.inner.reach_params { r.bed_conductance_m2_s = val; }
                }
            }
            "manning_n" => {
                if let Some(i) = target_idx {
                    if let Some(r) = self.inner.reach_params.get_mut(i) { r.manning_n = val; }
                } else {
                    for r in &mut self.inner.reach_params { r.manning_n = val; }
                }
            }
            "lag_steps" => {
                if let Some(i) = target_idx {
                    if let Some(r) = self.inner.reach_params.get_mut(i) { r.lag_steps = val.max(0.0) as usize; }
                } else {
                    for r in &mut self.inner.reach_params { r.lag_steps = val.max(0.0) as usize; }
                }
            }
            _ => {
                return Err(pyo3::exceptions::PyKeyError::new_err(format!(
                    "Unknown parameter name: {name}"
                )));
            }
        }
        Ok(())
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

    /// Get a specific HRU parameter value by index and name
    fn get_hru_param(&self, hru_idx: usize, name: &str) -> PyResult<f64> {
        let hru = self.inner.hrus_params.get(hru_idx).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!("Invalid HRU index: {hru_idx}"))
        })?;
        match name {
            "area_m2" => Ok(hru.area_m2),
            "canopy_max_storage_mm" => Ok(hru.canopy_max_storage_mm),
            "vic_b_infilt" => Ok(hru.vic_b_infilt),
            "linear_interflow_k" => Ok(hru.linear_interflow_k),
            "arno_d1" => Ok(hru.arno_d1),
            "arno_d2" => Ok(hru.arno_d2),
            _ => Err(pyo3::exceptions::PyKeyError::new_err(format!("Unknown HRU parameter: {name}"))),
        }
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
}

/// Return JSON model schema
#[pyfunction(name = "schema")]
fn get_schema() -> String {
    export_catalog_json()
}

#[pymodule]
fn _drip(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyModelConfig>()?;
    m.add_class::<PyModel>()?;
    m.add_class::<PyNeuralTrainer>()?;
    m.add_function(wrap_pyfunction!(get_schema, m)?)?;
    Ok(())
}

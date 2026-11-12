use serde::{Deserialize, Serialize};

use crate::config::ModelConfig;
use crate::network::ReachNetwork;
use crate::physics::{
    baseflow::step_baseflow,
    canopy::step_canopy,
    et::{compute_pet, partition_aet},
    groundwater::{step_aquifer_column, step_lateral_darcy, step_stream_aquifer_exchange},
    infiltration::step_infiltration,
    percolation::step_percolation,
    rain_snow::partition_rain_snow,
    routing::step_reach_routing,
    snow::step_snow,
    transform::step_transform,
};
use crate::types::{
    AquiferFluxes, AquiferParams, AquiferState, Forcing, HruFluxes, HruParams, HruState,
    LateralConnection, ReachFluxes, ReachParams, ReachState,
};

/// Diagnostic summary of domain-wide mass balance for a timestep.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MassBalanceReport {
    pub precipitation_m3: f64,
    pub external_inflow_m3: f64,
    pub evapotranspiration_m3: f64,
    pub streamflow_outlet_m3: f64,
    pub diversion_outflow_m3: f64,
    pub deep_leakage_m3: f64,
    pub storage_change_m3: f64,
    pub balance_error_m3: f64,
}

/// Output data from a single model timestep.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepOutput {
    /// Streamflow outflow per reach in m³/s.
    pub reach_outflow_m3_s: Vec<f64>,
    /// HRU surface runoff per HRU in mm.
    pub hru_surface_runoff_mm: Vec<f64>,
    /// HRU overland flow runoff per HRU in mm.
    pub hru_overland_flow_mm: Vec<f64>,
    /// HRU overland ponded storage per HRU in mm.
    pub hru_overland_storage_mm: Vec<f64>,
    /// HRU total evapotranspiration in mm.
    pub hru_et_mm: Vec<f64>,
    /// HRU snow water equivalent in mm.
    pub hru_swe_mm: Vec<f64>,
    /// Root-zone soil moisture fraction per HRU.
    pub hru_soil_moisture: Vec<f64>,
    /// Deep aquifer recharge per HRU in mm.
    pub hru_recharge_mm: Vec<f64>,
    /// Aquifer groundwater head per unit in meters.
    pub aquifer_head_m: Vec<f64>,
    /// Mass balance summary for this timestep.
    pub mass_balance: MassBalanceReport,
}

/// Results from a complete multi-timestep simulation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimulationOutput {
    /// Streamflow time series: shape [timesteps, num_reaches] in m³/s.
    pub streamflow_m3_s: Vec<Vec<f64>>,
    /// Basin outlet streamflow time series in m³/s.
    pub outlet_flow_m3_s: Vec<f64>,
    /// Mean SWE across all HRUs over time in mm.
    pub mean_swe_mm: Vec<f64>,
    /// Mean soil moisture fraction across root zone over time.
    pub mean_soil_moisture: Vec<f64>,
    /// Total cumulative water balance error across the entire run in m³.
    pub cumulative_balance_error_m3: f64,
    /// Cumulative external inflow (irrigation + return flow) across the run in m³.
    #[serde(default)]
    pub external_inflow_m3: f64,
    /// Cumulative out-of-basin reach diversion volume across the run in m³.
    #[serde(default)]
    pub diversion_outflow_m3: f64,
    /// Cumulative deep aquifer leakage leaving the domain across the run in m³.
    #[serde(default)]
    pub deep_leakage_m3: f64,
    /// HRU evapotranspiration time series: shape [timesteps, num_hrus] in mm.
    pub hru_et_mm: Vec<Vec<f64>>,
    /// HRU surface runoff time series (infiltration excess): shape [timesteps, num_hrus] in mm.
    pub hru_surface_runoff_mm: Vec<Vec<f64>>,
    /// HRU overland flow time series: shape [timesteps, num_hrus] in mm.
    pub hru_overland_flow_mm: Vec<Vec<f64>>,
    /// HRU overland ponded storage time series: shape [timesteps, num_hrus] in mm.
    pub hru_overland_storage_mm: Vec<Vec<f64>>,
    /// HRU snow water equivalent time series: shape [timesteps, num_hrus] in mm.
    pub hru_swe_mm: Vec<Vec<f64>>,
    /// HRU root-zone soil moisture time series: shape [timesteps, num_hrus].
    pub hru_soil_moisture: Vec<Vec<f64>>,
    /// HRU deep recharge time series: shape [timesteps, num_hrus] in mm.
    pub hru_recharge_mm: Vec<Vec<f64>>,
}

/// The core Drip hydrological model instance.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DripModel {
    pub config: ModelConfig,
    pub hrus_params: Vec<HruParams>,
    pub hrus_state: Vec<HruState>,
    pub hrus_fluxes: Vec<HruFluxes>,
    pub aquifer_params: Vec<AquiferParams>,
    pub aquifer_state: Vec<AquiferState>,
    pub aquifer_fluxes: Vec<AquiferFluxes>,
    pub lateral_connections: Vec<LateralConnection>,
    pub reach_params: Vec<ReachParams>,
    pub reach_state: Vec<ReachState>,
    pub reach_fluxes: Vec<ReachFluxes>,
    pub network: ReachNetwork,
    pub elapsed_seconds: f64,
    #[serde(default)]
    pub initial_hrus_state: Vec<HruState>,
    #[serde(default)]
    pub initial_aquifer_state: Vec<AquiferState>,
    #[serde(default)]
    pub initial_reach_state: Vec<ReachState>,
}

impl DripModel {
    /// Create a new DripModel instance with uniform or custom configurations.
    pub fn new(
        config: ModelConfig,
        hrus_params: Vec<HruParams>,
        hrus_state: Vec<HruState>,
        aquifer_params: Vec<AquiferParams>,
        aquifer_state: Vec<AquiferState>,
        lateral_connections: Vec<LateralConnection>,
        reach_params: Vec<ReachParams>,
        reach_state: Vec<ReachState>,
        network: ReachNetwork,
    ) -> Result<Self, String> {
        let n_hru = hrus_params.len();
        let n_aq = aquifer_params.len();
        let n_reach = reach_params.len();

        if n_hru == 0 || n_reach == 0 {
            return Err("Model must have at least 1 HRU and 1 Reach".to_string());
        }
        if hrus_state.len() != n_hru {
            return Err(format!("Mismatch in HRU states count: {n_hru} params vs {} states", hrus_state.len()));
        }
        if aquifer_state.len() != n_aq {
            return Err("Mismatch in Aquifer states count".to_string());
        }
        if reach_state.len() != n_reach {
            return Err("Mismatch in Reach states count".to_string());
        }

        let hrus_fluxes = vec![HruFluxes::default(); n_hru];
        let aquifer_fluxes = vec![AquiferFluxes::default(); n_aq];
        let reach_fluxes = vec![ReachFluxes::default(); n_reach];
        let initial_hrus_state = hrus_state.clone();
        let initial_aquifer_state = aquifer_state.clone();
        let initial_reach_state = reach_state.clone();

        Ok(Self {
            config,
            hrus_params,
            hrus_state,
            hrus_fluxes,
            aquifer_params,
            aquifer_state,
            aquifer_fluxes,
            lateral_connections,
            reach_params,
            reach_state,
            reach_fluxes,
            network,
            elapsed_seconds: 0.0,
            initial_hrus_state,
            initial_aquifer_state,
            initial_reach_state,
        })
    }

    /// Reset dynamic states and fluxes back to snapshotted initial conditions.
    pub fn reset(&mut self) {
        let n_hru = self.hrus_params.len();
        let n_aq = self.aquifer_params.len();
        let n_reach = self.reach_params.len();

        if self.initial_hrus_state.len() == n_hru {
            self.hrus_state = self.initial_hrus_state.clone();
        } else {
            self.hrus_state = self
                .hrus_params
                .iter()
                .map(|p| HruState {
                    soil_moisture_fraction: vec![0.25; p.soil_layer_thickness_m.len().max(1)],
                    ..Default::default()
                })
                .collect();
        }
        if self.initial_aquifer_state.len() == n_aq {
            self.aquifer_state = self.initial_aquifer_state.clone();
        } else {
            self.aquifer_state = vec![AquiferState::default(); n_aq];
        }
        if self.initial_reach_state.len() == n_reach {
            self.reach_state = self.initial_reach_state.clone();
        } else {
            self.reach_state = vec![ReachState::default(); n_reach];
        }

        self.hrus_fluxes = vec![HruFluxes::default(); n_hru];
        self.aquifer_fluxes = vec![AquiferFluxes::default(); n_aq];
        self.reach_fluxes = vec![ReachFluxes::default(); n_reach];
        self.elapsed_seconds = 0.0;
    }

    /// Single lumped catchment helper.
    pub fn lumped_default() -> Self {
        let config = ModelConfig::default();
        let hru_params = vec![HruParams::default()];
        let hru_state = vec![HruState::default()];
        let aq_params = vec![AquiferParams::default()];
        let aq_state = vec![AquiferState::default()];
        let reach_params = vec![ReachParams::default()];
        let reach_state = vec![ReachState::default()];
        let network = ReachNetwork::single_reach(1);

        Self::new(
            config,
            hru_params,
            hru_state,
            aq_params,
            aq_state,
            Vec::new(),
            reach_params,
            reach_state,
            network,
        )
        .unwrap()
    }

    /// Create a single-catchment model initialized with literature-standard parameters for a model preset.
    pub fn from_preset(preset: crate::config::ModelPreset) -> Self {
        let config = ModelConfig::from_preset(preset);
        let mut hru_p = HruParams::default();
        let mut reach_p = ReachParams::default();
        let mut reach_s = ReachState::default();
        let mut aq_p = AquiferParams::default();
        let mut aq_s = AquiferState::default();

        match preset {
            crate::config::ModelPreset::HecHms => {
                hru_p.soil_layer_thickness_m = vec![1.0];
                hru_p.soil_porosity = vec![0.40];
                hru_p.soil_field_capacity = vec![0.25];
                hru_p.scs_curve_number = 80.0;
                hru_p.uh_lag_hours = 2.5;
                reach_p.muskingum_k_hours = 3.0;
                reach_p.muskingum_x = 0.2;
                reach_s.outflow_m3_s = 0.0;
                reach_s.storage_m3 = 0.0;
                reach_s.inflow_history_m3_s = vec![0.0; 50];
                aq_p.baseflow_k = 0.0;
                aq_s.storage_mm = 0.0;
            }
            crate::config::ModelPreset::Vic => {
                // 3 layers: thin surface, root zone, deep drainage layer
                hru_p.soil_layer_thickness_m = vec![0.10, 0.30, 1.50];
                hru_p.soil_porosity = vec![0.45, 0.43, 0.40];
                hru_p.soil_field_capacity = vec![0.30, 0.28, 0.25];
                hru_p.vic_b_infilt = 0.20;
                hru_p.arno_d1 = 15.0;
                hru_p.arno_d2 = 0.60;
                hru_p.arno_d3 = 1.0;
                hru_p.arno_d4 = 2.0;
            }
            crate::config::ModelPreset::WrfHydro => {
                // Noah-MP 4-layer profile (total 2.0 m)
                hru_p.soil_layer_thickness_m = vec![0.10, 0.30, 0.60, 1.00];
                hru_p.soil_porosity = vec![0.43, 0.43, 0.41, 0.40];
                hru_p.soil_field_capacity = vec![0.28, 0.28, 0.26, 0.25];
                hru_p.noah_refkdt = 3.0;
                hru_p.tc_hours = 2.0;
                hru_p.clark_r_hours = 1.5;
                reach_p.manning_n = 0.035;
                aq_p.baseflow_k = 0.01;
                aq_p.baseflow_power = 1.5;
            }
            crate::config::ModelPreset::Swat => {
                // SWAT 4-layer agricultural soil profile
                hru_p.soil_layer_thickness_m = vec![0.05, 0.25, 0.70, 1.00];
                hru_p.soil_porosity = vec![0.44, 0.42, 0.40, 0.38];
                hru_p.soil_field_capacity = vec![0.30, 0.28, 0.26, 0.24];
                hru_p.scs_curve_number = 78.0;
                hru_p.swat_surlag = 4.0;
                hru_p.tc_hours = 3.0;
                hru_p.linear_interflow_k = 0.02;
                aq_p.baseflow_k = 0.048;
            }
            crate::config::ModelPreset::Topmodel => {
                hru_p.soil_layer_thickness_m = vec![0.20, 1.20];
                hru_p.soil_porosity = vec![0.45, 0.40];
                hru_p.soil_field_capacity = vec![0.32, 0.28];
                hru_p.topmodel_m = 0.035;
                hru_p.topmodel_ln_te = 2.5;
                hru_p.topmodel_ti_mean = 8.5;
            }
            crate::config::ModelPreset::Hbv => {
                hru_p.soil_layer_thickness_m = vec![0.30, 1.00];
                hru_p.soil_porosity = vec![0.45, 0.40];
                hru_p.soil_field_capacity = vec![0.32, 0.28];
                hru_p.hbv_beta = 2.0;
                hru_p.snow_melt_factor_mm_c_d = 3.5;
                hru_p.linear_interflow_k = 0.05;
                aq_p.baseflow_k = 0.02;
            }
            crate::config::ModelPreset::WflowSbm => {
                hru_p.soil_layer_thickness_m = vec![0.05, 0.05, 0.30, 0.80];
                hru_p.soil_porosity = vec![0.45, 0.43, 0.41, 0.39];
                hru_p.soil_field_capacity = vec![0.30, 0.28, 0.26, 0.24];
                hru_p.soil_wilting_point = vec![0.15, 0.14, 0.12, 0.10];
                hru_p.soil_residual_moisture = vec![0.05, 0.05, 0.04, 0.04];
                hru_p.soil_ksat_m_s = vec![1.5e-5, 1.0e-5, 5.0e-6, 2.0e-6];
                hru_p.soil_brooks_corey_lambda = vec![0.25, 0.25, 0.25, 0.25];
                hru_p.f_kv_decay_m = 1.0;
                hru_p.z_exp_m = 1.2;
                hru_p.canopy_max_storage_mm = 2.0;
                hru_p.specific_leaf_storage_mm = 0.2;
                hru_p.storage_wood_mm = 0.5;
                hru_p.canopy_k_extinction = 0.5;
                hru_p.snow_melt_factor_mm_c_d = 3.5;
                hru_p.snow_refreeze_factor = 0.05;
                hru_p.snow_whc = 0.10;
                hru_p.feddes_reduction_flag = true;
                hru_p.feddes_h1_cm = -10.0;
                hru_p.feddes_h2_cm = -100.0;
                hru_p.feddes_h3_low_cm = -800.0;
                hru_p.feddes_h3_high_cm = -400.0;
                hru_p.feddes_h4_cm = -16000.0;
                hru_p.capillary_max_depth_m = 2.0;
                hru_p.capillary_n = 2.0;
                aq_p.baseflow_k = 0.03;
            }
        }

        let num_layers = hru_p.soil_layer_thickness_m.len();
        let hru_s = HruState {
            soil_moisture_fraction: vec![0.25; num_layers],
            ..Default::default()
        };

        let network = ReachNetwork::single_reach(1);
        Self::new(
            config,
            vec![hru_p],
            vec![hru_s],
            vec![aq_p],
            vec![aq_s],
            Vec::new(),
            vec![reach_p],
            vec![reach_s],
            network,
        )
        .unwrap()
    }

    /// Calculate total domain water storage in m³.
    pub fn total_storage_m3(&self) -> f64 {
        let mut total_m3 = 0.0;

        // HRUs storage (canopy + snow + soil + overland)
        for (p, s) in self.hrus_params.iter().zip(&self.hrus_state) {
            let canopy_m3 = s.canopy_storage_mm * 1e-3 * p.area_m2;
            let snow_m3 = (s.swe_mm + s.snow_liquid_mm + s.glacier_store_mm * p.glacier_fraction) * 1e-3 * p.area_m2;
            let mut soil_m3 = 0.0;
            for (i, &thick) in p.soil_layer_thickness_m.iter().enumerate() {
                let theta = s.soil_moisture_fraction.get(i).copied().unwrap_or(0.0);
                soil_m3 += theta * thick * p.area_m2;
            }
            let overland_m3 = (s.overland_storage_mm + s.paddy_depth_mm + s.runoff_queue_mm.iter().sum::<f64>()) * 1e-3 * p.area_m2;
            total_m3 += canopy_m3 + snow_m3 + soil_m3 + overland_m3;
        }

        // Aquifer storage
        for (aq_p, aq_s) in self.aquifer_params.iter().zip(&self.aquifer_state) {
            total_m3 += (aq_s.storage_mm + aq_s.deep_storage_mm) * 1e-3 * aq_p.area_m2;
        }

        // Reach channel storage
        for r_s in &self.reach_state {
            total_m3 += r_s.storage_m3;
        }

        total_m3
    }

    /// Advance model by one timestep dt.
    pub fn step(&mut self, forcings: &[Forcing]) -> StepOutput {
        let dt = self.config.dt_seconds;
        let initial_storage_m3 = self.total_storage_m3();

        let n_hru = self.hrus_params.len();
        let n_aq = self.aquifer_params.len();
        let n_reach = self.reach_params.len();

        let mut total_precip_m3 = 0.0;
        let mut external_inflow_m3 = 0.0;
        let mut total_et_m3 = 0.0;
        let mut deep_leakage_m3 = 0.0;

        // 1. Step HRUs across columns
        let config = self.config;
        let mut hru_lateral_interflow_mm = vec![0.0; n_hru];
        let mut hru_deep_recharge_mm = vec![0.0; n_hru];
        let mut hru_runon_mm = vec![0.0; n_hru];

        // Determine current month index (0..11) from forcing calendar month or elapsed model time
        let month_idx = if let Some(m) = forcings.first().and_then(|f| f.month) {
            (m.clamp(1, 12) - 1) as usize
        } else {
            let day_of_year = (self.elapsed_seconds / 86400.0) % 365.25;
            (day_of_year / 30.4375) as usize % 12
        };
        self.elapsed_seconds += dt;

        // Process HRUs in overland topological order if defined, otherwise 0..n_hru
        for order_pos in 0..n_hru {
            let i = self
                .network
                .overland_topo_order
                .as_ref()
                .map(|o| o[order_pos])
                .unwrap_or(order_pos);
            let forcing = forcings.get(i).unwrap_or(&forcings[0]);
            let params = &self.hrus_params[i];
            let state = &mut self.hrus_state[i];
            let fluxes = &mut self.hrus_fluxes[i];

            total_precip_m3 += forcing.precip_mm * 1e-3 * params.area_m2;

            // A. Rain/Snow
            let (rain, snow) = partition_rain_snow(forcing, params, config.rain_snow);
            fluxes.rain_mm = rain;
            fluxes.snow_mm = snow;

            // B. Canopy (with dynamic monthly LAI phenology)
            let (new_canopy_storage, throughfall) =
                step_canopy(state.canopy_storage_mm, rain, params, config.canopy, dt, month_idx);
            state.canopy_storage_mm = new_canopy_storage;
            fluxes.throughfall_mm = throughfall;

            // C. Snow
            let (melt, sub, ground_liquid, glacier_melt) = step_snow(
                state,
                params,
                snow,
                throughfall,
                forcing,
                config.snow,
                dt,
            );
            fluxes.snow_melt_mm = melt;
            fluxes.snow_sublimation_mm = sub;
            fluxes.glacier_melt_mm = glacier_melt;

            // D. Evapotranspiration (with dynamic monthly albedo and LAI extinction)
            let pet = compute_pet(forcing, params, config.et, dt, month_idx);
            fluxes.pet_mm = pet;
            let (c_evap, s_evap, trans) = partition_aet(pet, state, params, month_idx);

            // Update near-surface soil temperature (Wigmosta et al. 2009)
            state.soil_temp_c += params.w_soil * (forcing.temp_c - state.soil_temp_c);

            // Water demand and irrigation calculation
            let (irrig_applied, soil_irrig, ret_flow, paddy_ro, paddy_evap) =
                crate::physics::wflow::step_water_demand_and_irrigation(state, params, pet, dt);
            fluxes.canopy_evap_mm = c_evap;
            fluxes.soil_evap_mm = s_evap + paddy_evap;
            fluxes.transpiration_mm = trans;
            fluxes.irrigation_applied_mm = irrig_applied;
            fluxes.return_flow_mm = ret_flow;

            let total_hru_aet = c_evap + s_evap + paddy_evap + trans + sub;
            total_et_m3 += total_hru_aet * 1e-3 * params.area_m2;
            external_inflow_m3 += (irrig_applied + ret_flow) * 1e-3 * params.area_m2;

            // E. Infiltration & Runoff (including upslope run-on and soil irrigation)
            let liquid_in = ground_liquid + hru_runon_mm[i] + soil_irrig;
            fluxes.runon_mm = hru_runon_mm[i];
            let (runoff, infil) =
                step_infiltration(liquid_in, state, params, config.infiltration, dt);
            fluxes.surface_runoff_mm = runoff;

            // Transform overland runoff to subbasin direct runoff hydrograph
            let transformed_runoff =
                step_transform(runoff + paddy_ro, state, params, config.transform, dt);
            fluxes.transformed_runoff_mm = transformed_runoff;
            fluxes.overland_flow_mm = transformed_runoff;

            // Route overland flow to downslope receiving cell if overland routing is enabled
            if let Some(ref down_list) = self.network.overland_downstream {
                if let Some(down_hru) = down_list.get(i).copied().flatten() {
                    if down_hru < n_hru {
                        let vol_m3 = transformed_runoff * 1e-3 * params.area_m2;
                        let down_area = self.hrus_params[down_hru].area_m2.max(1.0);
                        hru_runon_mm[down_hru] += (vol_m3 / down_area) * 1000.0;
                    }
                }
            }

            // F. Vertical Soil Percolation
            let (perc, deep_recharge) =
                step_percolation(infil, state, params, config.percolation, dt);
            fluxes.percolation_mm = perc;
            fluxes.deep_recharge_mm = deep_recharge;
            hru_deep_recharge_mm[i] = deep_recharge;

            // G. Vadose Zone Baseflow / Interflow
            let interflow = step_baseflow(state, params, config.baseflow, dt);
            fluxes.interflow_mm = interflow;
            hru_lateral_interflow_mm[i] = interflow + ret_flow;
        }

        // 2. Step Aquifers
        let mut aquifer_baseflow_m3_s = vec![0.0; n_aq];
        let mut aquifer_recharge_vol_m3 = vec![0.0; n_aq];

        if n_aq == n_hru {
            // 1:1 HRU-to-Aquifer mapping
            for (i, &rech_mm) in hru_deep_recharge_mm.iter().enumerate() {
                aquifer_recharge_vol_m3[i] = rech_mm * 1e-3 * self.hrus_params[i].area_m2;
            }
        } else {
            // Aggregate sub-grid HRU land cover tiles to connected reach's aquifer
            for (hru_idx, &(reach_idx, weight)) in self.network.hru_to_reach.iter().enumerate() {
                if hru_idx < n_hru && reach_idx < n_reach {
                    let target_aq = self.reach_params[reach_idx]
                        .connected_aquifer_idx
                        .unwrap_or(reach_idx.min(n_aq - 1));
                    if target_aq < n_aq {
                        let rech_m3 = hru_deep_recharge_mm[hru_idx] * 1e-3 * self.hrus_params[hru_idx].area_m2 * weight;
                        aquifer_recharge_vol_m3[target_aq] += rech_m3;
                    }
                }
            }
        }

        for i in 0..n_aq {
            let aq_p = &self.aquifer_params[i];
            let recharge = if aq_p.area_m2 > 0.0 {
                (aquifer_recharge_vol_m3[i] / aq_p.area_m2) * 1e3
            } else {
                0.0
            };
            let aq_s = &mut self.aquifer_state[i];
            let hru_i = i.min(n_hru - 1);
            let soil_s = &mut self.hrus_state[hru_i];
            let soil_p = &self.hrus_params[hru_i];

            let fluxes = step_aquifer_column(
                aq_s,
                aq_p,
                recharge,
                soil_s,
                soil_p,
                config.groundwater,
                dt,
            );
            if i < n_hru {
                self.hrus_fluxes[i].leakage_mm = fluxes.leakage_mm;
            }
            deep_leakage_m3 += fluxes.leakage_mm * 1e-3 * aq_p.area_m2;
            let q_baseflow_m3 = (fluxes.baseflow_mm + fluxes.karst_conduit_flow_mm) * 1e-3 * aq_p.area_m2;
            aquifer_baseflow_m3_s[i] = q_baseflow_m3 / dt;
            self.aquifer_fluxes[i] = fluxes;
        }

        // Lateral Darcy across connected aquifer cells
        step_lateral_darcy(
            &mut self.aquifer_state,
            &self.aquifer_params,
            &self.lateral_connections,
            config.lateral_gw,
            dt,
        );

        // 3. Step Channel Routing DAG
        // Aggregate lateral inflows from HRUs into Reaches (in m³/s)
        let mut reach_lateral_inflows_m3_s = vec![0.0; n_reach];
        for (hru_idx, &(reach_idx, weight)) in self.network.hru_to_reach.iter().enumerate() {
            if hru_idx < n_hru && reach_idx < n_reach {
                let has_overland_downstream = self.network.overland_downstream
                    .as_ref()
                    .and_then(|downs| downs.get(hru_idx).copied().flatten())
                    .is_some();

                let overland_runoff_to_reach = if has_overland_downstream {
                    0.0
                } else {
                    self.hrus_fluxes[hru_idx].transformed_runoff_mm
                };

                let area_m2 = self.hrus_params[hru_idx].area_m2;
                let runoff_m3 = (overland_runoff_to_reach + hru_lateral_interflow_mm[hru_idx])
                    * 1e-3
                    * area_m2;
                reach_lateral_inflows_m3_s[reach_idx] += (runoff_m3 / dt) * weight;
            }
        }

        // Add groundwater baseflow to connected reach
        for (i, &q_gw) in aquifer_baseflow_m3_s.iter().enumerate() {
            let r_idx = if i < self.network.hru_to_reach.len() {
                self.network.hru_to_reach[i].0.min(n_reach - 1)
            } else {
                i.min(n_reach - 1)
            };
            reach_lateral_inflows_m3_s[r_idx] += q_gw;
        }

        // Execute Reach Routing in Topological Level-Set Order
        let mut upstream_inflows_m3_s = vec![0.0; n_reach];
        let mut outlet_flow_m3 = 0.0;
        let mut diversion_outflow_m3 = 0.0;

        for level in &self.network.level_sets {
            for &reach_idx in level {
                let r_params = &self.reach_params[reach_idx];
                let r_state = &mut self.reach_state[reach_idx];

                // Bi-directional stream-aquifer exchange
                let stream_aq_exchange_m3_s = if let Some(aq_idx) = r_params.connected_aquifer_idx {
                    if aq_idx < n_aq {
                        step_stream_aquifer_exchange(
                            &mut self.aquifer_state[aq_idx],
                            &self.aquifer_params[aq_idx],
                            r_state,
                            r_params,
                            config.stream_aquifer,
                            dt,
                        )
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };

                let u_inflow = upstream_inflows_m3_s[reach_idx];
                let lat_inflow = reach_lateral_inflows_m3_s[reach_idx];
                let routing_opt = r_params.routing_override.unwrap_or(config.routing);

                let fluxes = step_reach_routing(
                    r_state,
                    r_params,
                    u_inflow,
                    lat_inflow,
                    stream_aq_exchange_m3_s,
                    routing_opt,
                    dt,
                );
                self.reach_fluxes[reach_idx] = fluxes.clone();

                // Route outflow to downstream reach or basin outlet
                if let Some(down_idx) = self.network.downstream[reach_idx] {
                    upstream_inflows_m3_s[down_idx] += fluxes.outflow_m3_s;
                } else {
                    // Outlet reach
                    outlet_flow_m3 += fluxes.outflow_m3_s * dt;
                }

                // Route diverted outflow
                if fluxes.diverted_outflow_m3_s > 0.0 {
                    if let Some(div_target) = r_params.diversion_target_reach {
                        if div_target < n_reach {
                            upstream_inflows_m3_s[div_target] += fluxes.diverted_outflow_m3_s;
                        } else {
                            diversion_outflow_m3 += fluxes.diverted_outflow_m3_s * dt;
                        }
                    } else {
                        // Diverted out of the basin domain
                        diversion_outflow_m3 += fluxes.diverted_outflow_m3_s * dt;
                    }
                }
            }
        }

        // 4. Domain Mass Balance Accounting
        let final_storage_m3 = self.total_storage_m3();
        let delta_storage_m3 = final_storage_m3 - initial_storage_m3;
        let expected_delta_storage_m3 = (total_precip_m3 + external_inflow_m3)
            - (total_et_m3 + outlet_flow_m3 + diversion_outflow_m3 + deep_leakage_m3);
        let balance_error_m3 = (delta_storage_m3 - expected_delta_storage_m3).abs();

        let report = MassBalanceReport {
            precipitation_m3: total_precip_m3,
            external_inflow_m3,
            evapotranspiration_m3: total_et_m3,
            streamflow_outlet_m3: outlet_flow_m3,
            diversion_outflow_m3,
            deep_leakage_m3,
            storage_change_m3: delta_storage_m3,
            balance_error_m3,
        };

        let mut hru_sm = Vec::with_capacity(n_hru);
        for (p, s) in self.hrus_params.iter().zip(&self.hrus_state) {
            let mut thick_sum = 0.0;
            let mut sm_sum = 0.0;
            for (layer_i, &th) in p.soil_layer_thickness_m.iter().enumerate() {
                let theta = s.soil_moisture_fraction.get(layer_i).copied().unwrap_or(0.0);
                sm_sum += theta * th;
                thick_sum += th;
            }
            hru_sm.push(if thick_sum > 0.0 { sm_sum / thick_sum } else { 0.0 });
        }

        StepOutput {
            reach_outflow_m3_s: self.reach_fluxes.iter().map(|f| f.outflow_m3_s).collect(),
            hru_surface_runoff_mm: self.hrus_fluxes.iter().map(|f| f.surface_runoff_mm).collect(),
            hru_overland_flow_mm: self.hrus_fluxes.iter().map(|f| f.overland_flow_mm).collect(),
            hru_overland_storage_mm: self.hrus_state.iter().map(|s| s.overland_storage_mm).collect(),
            hru_et_mm: self
                .hrus_fluxes
                .iter()
                .map(|f| f.canopy_evap_mm + f.soil_evap_mm + f.transpiration_mm + f.snow_sublimation_mm)
                .collect(),
            hru_swe_mm: self.hrus_state.iter().map(|s| s.swe_mm).collect(),
            hru_soil_moisture: hru_sm,
            hru_recharge_mm: self.hrus_fluxes.iter().map(|f| f.deep_recharge_mm).collect(),
            aquifer_head_m: self.aquifer_state.iter().map(|s| s.head_m).collect(),
            mass_balance: report,
        }
    }

    /// Run full simulation across a time series of forcings.
    pub fn run(&mut self, time_forcings: &[Vec<Forcing>]) -> SimulationOutput {
        self.run_with_options(time_forcings.len(), true, |t, buf| {
            buf.clear();
            buf.extend_from_slice(&time_forcings[t]);
        })
    }

    /// Run full simulation with optional HRU spatial grid collection (`return_grids`).
    pub fn run_with_options<F>(
        &mut self,
        t_steps: usize,
        return_grids: bool,
        mut fill_forcings: F,
    ) -> SimulationOutput
    where
        F: FnMut(usize, &mut Vec<Forcing>),
    {
        let mut streamflow_m3_s = Vec::with_capacity(t_steps);
        let mut outlet_flow_m3_s = Vec::with_capacity(t_steps);
        let mut mean_swe_mm = Vec::with_capacity(t_steps);
        let mut mean_soil_moisture = Vec::with_capacity(t_steps);
        let mut cumulative_balance_error_m3 = 0.0;
        let mut external_inflow_m3 = 0.0;
        let mut diversion_outflow_m3 = 0.0;
        let mut deep_leakage_m3 = 0.0;

        let cap = if return_grids { t_steps } else { 0 };
        let mut hru_et_mm = Vec::with_capacity(cap);
        let mut hru_surface_runoff_mm = Vec::with_capacity(cap);
        let mut hru_overland_flow_mm = Vec::with_capacity(cap);
        let mut hru_overland_storage_mm = Vec::with_capacity(cap);
        let mut hru_swe_mm = Vec::with_capacity(cap);
        let mut hru_soil_moisture = Vec::with_capacity(cap);
        let mut hru_recharge_mm = Vec::with_capacity(cap);

        let mut step_forcings = Vec::with_capacity(self.hrus_params.len());

        for t in 0..t_steps {
            fill_forcings(t, &mut step_forcings);
            let out = self.step(&step_forcings);
            cumulative_balance_error_m3 += out.mass_balance.balance_error_m3;
            external_inflow_m3 += out.mass_balance.external_inflow_m3;
            diversion_outflow_m3 += out.mass_balance.diversion_outflow_m3;
            deep_leakage_m3 += out.mass_balance.deep_leakage_m3;

            let outlet_q = out.reach_outflow_m3_s.last().copied().unwrap_or(0.0);
            outlet_flow_m3_s.push(outlet_q);
            streamflow_m3_s.push(out.reach_outflow_m3_s);

            let swe_avg = out.hru_swe_mm.iter().sum::<f64>() / out.hru_swe_mm.len().max(1) as f64;
            mean_swe_mm.push(swe_avg);

            let sm_avg = out.hru_soil_moisture.iter().sum::<f64>() / out.hru_soil_moisture.len().max(1) as f64;
            mean_soil_moisture.push(sm_avg);

            if return_grids {
                hru_et_mm.push(out.hru_et_mm);
                hru_surface_runoff_mm.push(out.hru_surface_runoff_mm);
                hru_overland_flow_mm.push(out.hru_overland_flow_mm);
                hru_overland_storage_mm.push(out.hru_overland_storage_mm);
                hru_swe_mm.push(out.hru_swe_mm);
                hru_soil_moisture.push(out.hru_soil_moisture);
                hru_recharge_mm.push(out.hru_recharge_mm);
            }
        }

        SimulationOutput {
            streamflow_m3_s,
            outlet_flow_m3_s,
            mean_swe_mm,
            mean_soil_moisture,
            cumulative_balance_error_m3,
            external_inflow_m3,
            diversion_outflow_m3,
            deep_leakage_m3,
            hru_et_mm,
            hru_surface_runoff_mm,
            hru_overland_flow_mm,
            hru_overland_storage_mm,
            hru_swe_mm,
            hru_soil_moisture,
            hru_recharge_mm,
        }
    }

    /// Set a scalar parameter by name (supports optional `_<idx>` suffix for subbasin/aquifer/reach index).
    pub fn set_param(&mut self, name: &str, val: f64) -> Result<(), String> {
        let (base_name, target_idx) = if let Some(pos) = name.rfind('_') {
            if let Ok(idx) = name[pos + 1..].parse::<usize>() {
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
                    if let Some(hru) = self.hrus_params.get_mut(i) {
                        hru.area_m2 = val;
                    }
                    if let Some(aq) = self.aquifer_params.get_mut(i) {
                        aq.area_m2 = val;
                    }
                } else {
                    for hru in &mut self.hrus_params {
                        hru.area_m2 = val;
                    }
                    for aq in &mut self.aquifer_params {
                        aq.area_m2 = val;
                    }
                }
                return Ok(());
            }
            "initial_gw_storage_mm" => {
                if let Some(i) = target_idx {
                    if let Some(aq) = self.aquifer_state.get_mut(i) {
                        aq.storage_mm = val;
                        aq.deep_storage_mm = val * 0.5;
                    }
                    if let Some(aq_init) = self.initial_aquifer_state.get_mut(i) {
                        aq_init.storage_mm = val;
                        aq_init.deep_storage_mm = val * 0.5;
                    }
                } else {
                    for aq in &mut self.aquifer_state {
                        aq.storage_mm = val;
                        aq.deep_storage_mm = val * 0.5;
                    }
                    for aq_init in &mut self.initial_aquifer_state {
                        aq_init.storage_mm = val;
                        aq_init.deep_storage_mm = val * 0.5;
                    }
                }
                return Ok(());
            }
            "initial_reach_flow_m3_s" => {
                if let Some(i) = target_idx {
                    if let Some(r) = self.reach_state.get_mut(i) {
                        r.outflow_m3_s = val;
                        r.inflow_history_m3_s = vec![val; 50];
                    }
                    if let Some(r_init) = self.initial_reach_state.get_mut(i) {
                        r_init.outflow_m3_s = val;
                        r_init.inflow_history_m3_s = vec![val; 50];
                    }
                } else {
                    for r in &mut self.reach_state {
                        r.outflow_m3_s = val;
                        r.inflow_history_m3_s = vec![val; 50];
                    }
                    for r_init in &mut self.initial_reach_state {
                        r_init.outflow_m3_s = val;
                        r_init.inflow_history_m3_s = vec![val; 50];
                    }
                }
                return Ok(());
            }
            "initial_reach_storage_m3" => {
                if let Some(i) = target_idx {
                    if let Some(r) = self.reach_state.get_mut(i) {
                        r.storage_m3 = val;
                    }
                    if let Some(r_init) = self.initial_reach_state.get_mut(i) {
                        r_init.storage_m3 = val;
                    }
                } else {
                    for r in &mut self.reach_state {
                        r.storage_m3 = val;
                    }
                    for r_init in &mut self.initial_reach_state {
                        r_init.storage_m3 = val;
                    }
                }
                return Ok(());
            }
            _ => {}
        }

        let mut matched = false;
        if let Some(i) = target_idx {
            if let Some(hru) = self.hrus_params.get_mut(i) {
                matched |= hru.set_scalar_param(base_name, val);
            }
            if let Some(aq) = self.aquifer_params.get_mut(i) {
                matched |= aq.set_scalar_param(base_name, val);
            }
            if let Some(r) = self.reach_params.get_mut(i) {
                matched |= r.set_scalar_param(base_name, val);
            }
        } else {
            for hru in &mut self.hrus_params {
                matched |= hru.set_scalar_param(base_name, val);
            }
            for aq in &mut self.aquifer_params {
                matched |= aq.set_scalar_param(base_name, val);
            }
            for r in &mut self.reach_params {
                matched |= r.set_scalar_param(base_name, val);
            }
        }

        if matched {
            Ok(())
        } else {
            Err(format!("Unknown parameter name: {name}"))
        }
    }

    /// Set a vector parameter (e.g. soil layers, root fractions, monthly phenology, reservoir tables).
    pub fn set_array_param(
        &mut self,
        name: &str,
        values: Vec<f64>,
        target_idx: Option<usize>,
    ) -> Result<(), String> {
        let mut matched = false;
        let sync_soil_layers = name == "soil_layer_thickness_m";
        let n_layers = values.len();

        if let Some(i) = target_idx {
            if let Some(hru) = self.hrus_params.get_mut(i) {
                matched |= hru.set_vec_param(name, values.clone())?;
                if sync_soil_layers {
                    if let Some(s) = self.hrus_state.get_mut(i) {
                        s.soil_moisture_fraction.resize(n_layers, 0.25);
                    }
                    if let Some(s_init) = self.initial_hrus_state.get_mut(i) {
                        s_init.soil_moisture_fraction.resize(n_layers, 0.25);
                    }
                }
            }
            if let Some(r) = self.reach_params.get_mut(i) {
                matched |= r.set_vec_param(name, values);
            }
        } else {
            for (i, hru) in self.hrus_params.iter_mut().enumerate() {
                matched |= hru.set_vec_param(name, values.clone())?;
                if sync_soil_layers {
                    if let Some(s) = self.hrus_state.get_mut(i) {
                        s.soil_moisture_fraction.resize(n_layers, 0.25);
                    }
                    if let Some(s_init) = self.initial_hrus_state.get_mut(i) {
                        s_init.soil_moisture_fraction.resize(n_layers, 0.25);
                    }
                }
            }
            for r in &mut self.reach_params {
                matched |= r.set_vec_param(name, values.clone());
            }
        }

        if matched {
            Ok(())
        } else {
            Err(format!("Unknown vector parameter name: {name}"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_engine_mass_balance_conservation() {
        let mut model = DripModel::lumped_default();
        let forcing = Forcing {
            precip_mm: 20.0,
            temp_c: 12.0,
            solar_rad_w_m2: 200.0,
            vapor_pressure_kpa: 1.0,
            wind_speed_m_s: 2.0,
            ..Default::default()
        };

        for _ in 0..10 {
            let out = model.step(&[forcing.clone()]);
            // Mass balance error must be tiny compared to total flux
            assert!(
                out.mass_balance.balance_error_m3 < 1e-4,
                "Domain mass balance error exceeded tolerance: {}",
                out.mass_balance.balance_error_m3
            );
        }
    }

    #[test]
    fn test_wflow_open_boundary_and_reset_conservation() {
        let mut model = DripModel::from_preset(crate::config::ModelPreset::WflowSbm);
        assert_eq!(model.hrus_state[0].soil_moisture_fraction.len(), 4);

        model.set_param("irrigation_trigger", 1.0).unwrap();
        model.set_param("irrigation_efficiency", 0.8).unwrap();
        model.set_param("paddy_h_opt_mm", 50.0).unwrap();
        model.set_param("non_irrigation_gross_demand_mm_d", 10.0).unwrap();
        model.set_param("non_irrigation_net_demand_mm_d", 4.0).unwrap();
        model.set_param("max_leakage_mm_d", 3.0).unwrap();
        model.set_param("initial_gw_storage_mm", 120.0).unwrap();

        let forcing = Forcing {
            precip_mm: 15.0,
            temp_c: 20.0,
            ..Default::default()
        };

        for _ in 0..5 {
            let out = model.step(&[forcing.clone()]);
            assert!(out.mass_balance.external_inflow_m3 > 0.0);
            assert!(out.mass_balance.deep_leakage_m3 > 0.0);
            assert!(
                out.mass_balance.balance_error_m3 < 1e-4,
                "Open-boundary mass error: {}",
                out.mass_balance.balance_error_m3
            );
        }

        model.reset();
        assert_eq!(model.hrus_state[0].soil_moisture_fraction.len(), 4);
        assert!((model.aquifer_state[0].storage_mm - 120.0).abs() < 1e-10);
        assert_eq!(model.elapsed_seconds, 0.0);
    }
}

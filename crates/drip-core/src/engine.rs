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
};
use crate::types::{
    AquiferFluxes, AquiferParams, AquiferState, Forcing, HruFluxes, HruParams, HruState,
    LateralConnection, ReachFluxes, ReachParams, ReachState,
};

/// Diagnostic summary of domain-wide mass balance for a timestep.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MassBalanceReport {
    pub precipitation_m3: f64,
    pub evapotranspiration_m3: f64,
    pub streamflow_outlet_m3: f64,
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
    /// HRU total evapotranspiration in mm.
    pub hru_et_mm: Vec<f64>,
    /// HRU snow water equivalent in mm.
    pub hru_swe_mm: Vec<f64>,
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
        })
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

    /// Calculate total domain water storage in m³.
    pub fn total_storage_m3(&self) -> f64 {
        let mut total_m3 = 0.0;

        // HRUs storage (canopy + snow + soil)
        for (p, s) in self.hrus_params.iter().zip(&self.hrus_state) {
            let canopy_m3 = s.canopy_storage_mm * 1e-3 * p.area_m2;
            let snow_m3 = (s.swe_mm + s.snow_liquid_mm) * 1e-3 * p.area_m2;
            let mut soil_m3 = 0.0;
            for (i, &thick) in p.soil_layer_thickness_m.iter().enumerate() {
                let theta = s.soil_moisture_fraction.get(i).copied().unwrap_or(0.0);
                soil_m3 += theta * thick * p.area_m2;
            }
            total_m3 += canopy_m3 + snow_m3 + soil_m3;
        }

        // Aquifer storage
        for (_aq_p, aq_s) in self.aquifer_params.iter().zip(&self.aquifer_state) {
            // Assume 1 km² per aquifer cell if not specified
            let aq_area_m2 = 1_000_000.0;
            total_m3 += (aq_s.storage_mm + aq_s.deep_storage_mm) * 1e-3 * aq_area_m2;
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
        let mut total_et_m3 = 0.0;

        // 1. Step HRUs in parallel across columns
        let config = self.config;
        let mut hru_lateral_interflow_mm = vec![0.0; n_hru];
        let mut hru_deep_recharge_mm = vec![0.0; n_hru];

        // Process HRUs
        for i in 0..n_hru {
            let forcing = forcings.get(i).unwrap_or(&forcings[0]);
            let params = &self.hrus_params[i];
            let state = &mut self.hrus_state[i];
            let fluxes = &mut self.hrus_fluxes[i];

            total_precip_m3 += forcing.precip_mm * 1e-3 * params.area_m2;

            // A. Rain/Snow
            let (rain, snow) = partition_rain_snow(forcing, params, config.rain_snow);
            fluxes.rain_mm = rain;
            fluxes.snow_mm = snow;

            // B. Canopy
            let (new_canopy_storage, throughfall) =
                step_canopy(state.canopy_storage_mm, rain, params, config.canopy, dt);
            state.canopy_storage_mm = new_canopy_storage;
            fluxes.throughfall_mm = throughfall;

            // C. Snow
            let (melt, sub, ground_liquid) = step_snow(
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

            // D. Evapotranspiration
            let pet = compute_pet(forcing, params, config.et, dt);
            fluxes.pet_mm = pet;
            let (c_evap, s_evap, trans) = partition_aet(pet, state, params);
            fluxes.canopy_evap_mm = c_evap;
            fluxes.soil_evap_mm = s_evap;
            fluxes.transpiration_mm = trans;
            let total_hru_aet = c_evap + s_evap + trans + sub;
            total_et_m3 += total_hru_aet * 1e-3 * params.area_m2;

            // E. Infiltration & Runoff
            let (runoff, infil) =
                step_infiltration(ground_liquid, state, params, config.infiltration, dt);
            fluxes.surface_runoff_mm = runoff;

            // F. Vertical Soil Percolation
            let (perc, deep_recharge) =
                step_percolation(infil, state, params, config.percolation, dt);
            fluxes.percolation_mm = perc;
            fluxes.deep_recharge_mm = deep_recharge;
            hru_deep_recharge_mm[i] = deep_recharge;

            // G. Vadose Zone Baseflow / Interflow
            let interflow = step_baseflow(state, params, config.baseflow, dt);
            fluxes.interflow_mm = interflow;
            hru_lateral_interflow_mm[i] = interflow;
        }

        // 2. Step Aquifers
        let mut aquifer_baseflow_m3_s = vec![0.0; n_aq];
        for i in 0..n_aq {
            // Aggregate recharge from HRUs mapping to this aquifer (default 1:1 or first)
            let recharge = hru_deep_recharge_mm.get(i).copied().unwrap_or(0.0);
            let aq_p = &self.aquifer_params[i];
            let aq_s = &mut self.aquifer_state[i];
            let soil_s = &mut self.hrus_state[i.min(n_hru - 1)];
            let soil_p = &self.hrus_params[i.min(n_hru - 1)];

            let fluxes = step_aquifer_column(
                aq_s,
                aq_p,
                recharge,
                soil_s,
                soil_p,
                config.groundwater,
                dt,
            );
            self.aquifer_fluxes[i] = fluxes.clone();

            // Convert aquifer baseflow mm/timestep on 1 km² to m³/s
            let q_baseflow_m3 = (fluxes.baseflow_mm + fluxes.karst_conduit_flow_mm) * 1e-3 * 1_000_000.0;
            aquifer_baseflow_m3_s[i] = q_baseflow_m3 / dt;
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
                let area_m2 = self.hrus_params[hru_idx].area_m2;
                let runoff_m3 = (self.hrus_fluxes[hru_idx].surface_runoff_mm
                    + hru_lateral_interflow_mm[hru_idx])
                    * 1e-3
                    * area_m2;
                reach_lateral_inflows_m3_s[reach_idx] += (runoff_m3 / dt) * weight;
            }
        }

        // Add groundwater baseflow to connected reach
        for (i, &q_gw) in aquifer_baseflow_m3_s.iter().enumerate() {
            let r_idx = i.min(n_reach - 1);
            reach_lateral_inflows_m3_s[r_idx] += q_gw;
        }

        // Execute Reach Routing in Topological Level-Set Order
        let mut upstream_inflows_m3_s = vec![0.0; n_reach];
        let mut outlet_flow_m3 = 0.0;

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

                let fluxes = step_reach_routing(
                    r_state,
                    r_params,
                    u_inflow,
                    lat_inflow,
                    stream_aq_exchange_m3_s,
                    config.routing,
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
            }
        }

        // 4. Domain Mass Balance Accounting
        let final_storage_m3 = self.total_storage_m3();
        let delta_storage_m3 = final_storage_m3 - initial_storage_m3;
        let expected_delta_storage_m3 = total_precip_m3 - total_et_m3 - outlet_flow_m3;
        let balance_error_m3 = (delta_storage_m3 - expected_delta_storage_m3).abs();

        let report = MassBalanceReport {
            precipitation_m3: total_precip_m3,
            evapotranspiration_m3: total_et_m3,
            streamflow_outlet_m3: outlet_flow_m3,
            storage_change_m3: delta_storage_m3,
            balance_error_m3,
        };

        StepOutput {
            reach_outflow_m3_s: self.reach_fluxes.iter().map(|f| f.outflow_m3_s).collect(),
            hru_surface_runoff_mm: self.hrus_fluxes.iter().map(|f| f.surface_runoff_mm).collect(),
            hru_et_mm: self
                .hrus_fluxes
                .iter()
                .map(|f| f.canopy_evap_mm + f.soil_evap_mm + f.transpiration_mm + f.snow_sublimation_mm)
                .collect(),
            hru_swe_mm: self.hrus_state.iter().map(|s| s.swe_mm).collect(),
            aquifer_head_m: self.aquifer_state.iter().map(|s| s.head_m).collect(),
            mass_balance: report,
        }
    }

    /// Run full simulation across a time series of forcings.
    pub fn run(&mut self, time_forcings: &[Vec<Forcing>]) -> SimulationOutput {
        let t_steps = time_forcings.len();

        let mut streamflow_m3_s = Vec::with_capacity(t_steps);
        let mut outlet_flow_m3_s = Vec::with_capacity(t_steps);
        let mut mean_swe_mm = Vec::with_capacity(t_steps);
        let mut mean_soil_moisture = Vec::with_capacity(t_steps);
        let mut cumulative_balance_error_m3 = 0.0;

        for forcings in time_forcings {
            let out = self.step(forcings);
            cumulative_balance_error_m3 += out.mass_balance.balance_error_m3;

            let outlet_q = out.reach_outflow_m3_s.last().copied().unwrap_or(0.0);
            outlet_flow_m3_s.push(outlet_q);
            streamflow_m3_s.push(out.reach_outflow_m3_s);

            let swe_avg = out.hru_swe_mm.iter().sum::<f64>() / out.hru_swe_mm.len().max(1) as f64;
            mean_swe_mm.push(swe_avg);

            let mut sm_sum = 0.0;
            let mut sm_count = 0;
            for hru_s in &self.hrus_state {
                for &theta in &hru_s.soil_moisture_fraction {
                    sm_sum += theta;
                    sm_count += 1;
                }
            }
            mean_soil_moisture.push(if sm_count > 0 { sm_sum / sm_count as f64 } else { 0.0 });
        }

        SimulationOutput {
            streamflow_m3_s,
            outlet_flow_m3_s,
            mean_swe_mm,
            mean_soil_moisture,
            cumulative_balance_error_m3,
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
}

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

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use smallvec::smallvec;

/// Zero-copy read-only view of meteorological forcings and optional reach controls for a single timestep.
/// Enables Rayon worker threads to read directly from strided/contiguous NumPy slices
/// without allocating or copying a per-step `Vec<Forcing>`.
pub trait ForcingView: Sync {
    fn forcing_for(&self, hru_i: usize) -> Forcing;
    fn first_month(&self) -> Option<u8>;

    /// Optional external boundary inflow injected into `reach_idx` in m³/s (transbasin import / gauge / upstream sub-basin).
    #[inline]
    fn reach_boundary_inflow(&self, _reach_idx: usize) -> f64 {
        0.0
    }

    /// Optional scheduled diversion extracted from `reach_idx` in m³/s.
    #[inline]
    fn reach_diversion(&self, _reach_idx: usize) -> f64 {
        0.0
    }

    /// Optional prescribed reservoir release for `reach_idx` in m³/s (`None` = use guide curve / passive spillway).
    #[inline]
    fn reach_prescribed_release(&self, _reach_idx: usize) -> Option<f64> {
        None
    }
}

impl ForcingView for [Forcing] {
    #[inline]
    fn forcing_for(&self, hru_i: usize) -> Forcing {
        self.get(hru_i)
            .or_else(|| self.first())
            .cloned()
            .unwrap_or_default()
    }

    #[inline]
    fn first_month(&self) -> Option<u8> {
        self.first().and_then(|f| f.month)
    }
}

impl ForcingView for &[Forcing] {
    #[inline]
    fn forcing_for(&self, hru_i: usize) -> Forcing {
        (*self).forcing_for(hru_i)
    }

    #[inline]
    fn first_month(&self) -> Option<u8> {
        (*self).first_month()
    }
}

use crate::config::ModelConfig;
use crate::network::ReachNetwork;
use crate::parallel::{
    disjoint_mut_refs, should_parallelize, with_thread_pool, PAR_HRU_THRESHOLD,
    PAR_REACH_THRESHOLD,
};
use crate::physics::{
    baseflow::step_baseflow,
    canopy::step_canopy,
    et::{compute_pet, partition_aet},
    groundwater::{step_aquifer_column, step_lateral_darcy, step_stream_aquifer_exchange},
    infiltration::step_infiltration,
    percolation::step_percolation,
    rain_snow::partition_rain_snow,
    routing::step_reach_routing_controlled,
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

/// Reusable per-step scratch buffers to avoid heap allocations inside hot simulation loops.
#[derive(Debug, Default)]
struct StepScratch {
    hru_lateral_interflow_mm: Vec<f64>,
    hru_deep_recharge_mm: Vec<f64>,
    hru_runon_mm: Vec<f64>,
    hru_non_irrig_demands: Vec<(f64, f64)>,
    hru_step_totals: Vec<(f64, f64, f64)>,
    aquifer_baseflow_m3_s: Vec<f64>,
    aquifer_recharge_vol_m3: Vec<f64>,
    aquifer_leakage_m3: Vec<f64>,
    reach_lateral_inflows_m3_s: Vec<f64>,
    upstream_inflows_m3_s: Vec<f64>,
    level_stream_aq_m3_s: Vec<f64>,
    level_direct_atm_m3: Vec<f64>,
}

impl Clone for StepScratch {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl StepScratch {
    fn prepare(&mut self, n_hru: usize, n_aq: usize, n_reach: usize, has_overland: bool) {
        self.hru_lateral_interflow_mm.clear();
        self.hru_lateral_interflow_mm.resize(n_hru, 0.0);
        self.hru_deep_recharge_mm.clear();
        self.hru_deep_recharge_mm.resize(n_hru, 0.0);
        if has_overland {
            self.hru_runon_mm.clear();
            self.hru_runon_mm.resize(n_hru, 0.0);
        }
        self.hru_non_irrig_demands.clear();
        self.hru_non_irrig_demands.resize(n_hru, (0.0, 0.0));
        self.hru_step_totals.clear();
        self.hru_step_totals.resize(n_hru, (0.0, 0.0, 0.0));

        self.aquifer_baseflow_m3_s.clear();
        self.aquifer_baseflow_m3_s.resize(n_aq, 0.0);
        self.aquifer_recharge_vol_m3.clear();
        self.aquifer_recharge_vol_m3.resize(n_aq, 0.0);
        self.aquifer_leakage_m3.clear();
        self.aquifer_leakage_m3.resize(n_aq, 0.0);

        self.reach_lateral_inflows_m3_s.clear();
        self.reach_lateral_inflows_m3_s.resize(n_reach, 0.0);
        self.upstream_inflows_m3_s.clear();
        self.upstream_inflows_m3_s.resize(n_reach, 0.0);
    }
}

#[derive(Clone, Copy)]
struct HruColumnResult {
    precip_m3: f64,
    et_m3: f64,
    external_inflow_m3: f64,
    deep_recharge_mm: f64,
    interflow_mm: f64,
    non_irrig_gross_mm: f64,
    non_irrig_ret_frac: f64,
    transformed_runoff_mm: f64,
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn step_single_hru(
    raw_forcing: &Forcing,
    params: &HruParams,
    state: &mut HruState,
    fluxes: &mut HruFluxes,
    config: ModelConfig,
    dt: f64,
    month_idx: usize,
    runon_mm: f64,
) -> HruColumnResult {
    let lapsed_forcing;
    let forcing = if params.temp_offset_c != 0.0 {
        let mut f = raw_forcing.clone();
        f.temp_c += params.temp_offset_c;
        f.temp_min_c += params.temp_offset_c;
        f.temp_max_c += params.temp_offset_c;
        lapsed_forcing = f;
        &lapsed_forcing
    } else {
        raw_forcing
    };

    let precip_m3 = forcing.precip_mm.max(0.0) * 1e-3 * params.area_m2;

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
    let (c_evap, s_evap, trans) = partition_aet(pet, state, params, month_idx, dt);

    // Update near-surface soil temperature (Wigmosta et al. 2009)
    state.soil_temp_c += params.w_soil * (forcing.temp_c - state.soil_temp_c);

    // Water demand and irrigation calculation
    let (irrig_applied, soil_irrig, non_irrig_gross, non_irrig_ret_frac, paddy_ro, paddy_evap) =
        crate::physics::wflow::step_water_demand_and_irrigation(state, params, pet, dt);
    fluxes.canopy_evap_mm = c_evap;
    fluxes.soil_evap_mm = s_evap + paddy_evap;
    fluxes.transpiration_mm = trans;
    fluxes.irrigation_applied_mm = irrig_applied;
    fluxes.return_flow_mm = 0.0;

    let total_hru_aet = c_evap + s_evap + paddy_evap + trans + sub;
    let et_m3 = total_hru_aet * 1e-3 * params.area_m2;
    let external_inflow_m3 = irrig_applied * 1e-3 * params.area_m2;

    // E. Infiltration & Runoff (including upslope run-on, soil irrigation, and per-HRU overrides)
    let liquid_in = ground_liquid + runon_mm + soil_irrig;
    fluxes.runon_mm = runon_mm;
    let infil_opt = params.infiltration_override.unwrap_or(config.infiltration);
    let (runoff, infil) = step_infiltration(liquid_in, state, params, infil_opt, dt);
    fluxes.surface_runoff_mm = runoff;

    // Transform overland runoff to subbasin direct runoff hydrograph
    let transform_opt = params.transform_override.unwrap_or(config.transform);
    let transformed_runoff = step_transform(runoff + paddy_ro, state, params, transform_opt, dt);
    fluxes.transformed_runoff_mm = transformed_runoff;
    fluxes.overland_flow_mm = transformed_runoff;

    // F. Vertical Soil Percolation
    let (perc, deep_recharge) = step_percolation(infil, state, params, config.percolation, dt);
    fluxes.percolation_mm = perc;
    fluxes.deep_recharge_mm = deep_recharge;

    // G. Vadose Zone Baseflow / Interflow
    // Avoid double-counting Topog_SBM lateral drainage when GroundwaterOption::WflowSbm is active
    let interflow = if config.baseflow == crate::config::BaseflowOption::WflowSbm
        && config.groundwater == crate::config::GroundwaterOption::WflowSbm
    {
        0.0
    } else {
        step_baseflow(state, params, config.baseflow, dt)
    };
    fluxes.interflow_mm = interflow;

    HruColumnResult {
        precip_m3,
        et_m3,
        external_inflow_m3,
        deep_recharge_mm: deep_recharge,
        interflow_mm: interflow,
        non_irrig_gross_mm: non_irrig_gross,
        non_irrig_ret_frac,
        transformed_runoff_mm: transformed_runoff,
    }
}

/// Current state/model serialization schema version.
pub const SCHEMA_VERSION: u32 = 1;

fn default_schema_version() -> u32 {
    SCHEMA_VERSION
}

/// The core Drip hydrological model instance.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DripModel {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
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
    #[serde(skip)]
    scratch: StepScratch,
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

        let mut model = Self {
            schema_version: SCHEMA_VERSION,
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
            scratch: StepScratch::default(),
        };
        model.normalize_and_validate()?;
        Ok(model)
    }

    /// Normalize cached DAG level sets (for legacy serialized snapshots) and validate integrity.
    pub fn normalize_and_validate(&mut self) -> Result<(), String> {
        self.network.ensure_level_sets()?;
        self.validate_integrity()
    }

    /// Validate structural, topological, and physical parameter integrity of the model.
    pub fn validate_integrity(&self) -> Result<(), String> {
        if self.schema_version == 0 || self.schema_version > SCHEMA_VERSION {
            return Err(format!(
                "Unsupported model schema_version {} (supported: 1..={SCHEMA_VERSION})",
                self.schema_version
            ));
        }
        if !self.config.dt_seconds.is_finite() || self.config.dt_seconds <= 0.0 {
            return Err(format!(
                "dt_seconds must be finite and strictly positive, got {}",
                self.config.dt_seconds
            ));
        }

        let n_hru = self.hrus_params.len();
        let n_aq = self.aquifer_params.len();
        let n_reach = self.reach_params.len();

        if n_hru == 0 || n_reach == 0 {
            return Err("Model must have at least 1 HRU and 1 Reach".to_string());
        }
        if self.hrus_state.len() != n_hru || self.hrus_fluxes.len() != n_hru {
            return Err("Mismatch in HRU state/fluxes lengths".to_string());
        }
        if self.aquifer_state.len() != n_aq || self.aquifer_fluxes.len() != n_aq {
            return Err("Mismatch in Aquifer state/fluxes lengths".to_string());
        }
        if self.reach_state.len() != n_reach || self.reach_fluxes.len() != n_reach {
            return Err("Mismatch in Reach state/fluxes lengths".to_string());
        }
        if self.network.downstream.len() != n_reach {
            return Err(format!(
                "Network downstream length ({}) does not match reach count ({n_reach})",
                self.network.downstream.len()
            ));
        }
        for (i, &down) in self.network.downstream.iter().enumerate() {
            if let Some(target) = down {
                if target >= n_reach {
                    return Err(format!("Reach {i} downstream index {target} out of bounds ({n_reach})"));
                }
            }
        }
        for level in &self.network.level_sets {
            let mut prev: Option<usize> = None;
            for &r_idx in level {
                if r_idx >= n_reach {
                    return Err(format!("Network level_sets contains out-of-bounds reach {r_idx}"));
                }
                if let Some(p) = prev {
                    if r_idx <= p {
                        return Err(format!(
                            "Network level_sets must be strictly ascending, got {p} then {r_idx}"
                        ));
                    }
                }
                prev = Some(r_idx);
            }
        }
        for (hru_i, &(r_idx, _)) in self.network.hru_to_reach.iter().enumerate() {
            if r_idx >= n_reach {
                return Err(format!("HRU {hru_i} mapped to out-of-bounds reach {r_idx}"));
            }
        }
        if let Some(ref ov_order) = self.network.overland_topo_order {
            if ov_order.len() != n_hru {
                return Err(format!(
                    "Overland topological order length ({}) does not match HRU count ({n_hru})",
                    ov_order.len()
                ));
            }
            for &idx in ov_order {
                if idx >= n_hru {
                    return Err(format!("Overland topo order contains out-of-bounds HRU {idx}"));
                }
            }
        }
        if let Some(ref ov_levels) = self.network.overland_level_sets {
            let mut total = 0usize;
            for level in ov_levels {
                let mut prev: Option<usize> = None;
                for &idx in level {
                    if idx >= n_hru {
                        return Err(format!("Overland level_sets contains out-of-bounds HRU {idx}"));
                    }
                    if let Some(p) = prev {
                        if idx <= p {
                            return Err(format!(
                                "Overland level_sets must be strictly ascending, got {p} then {idx}"
                            ));
                        }
                    }
                    prev = Some(idx);
                    total += 1;
                }
            }
            if total != n_hru {
                return Err(format!(
                    "Overland level_sets covers {total} HRUs, expected {n_hru}"
                ));
            }
        }

        let default_aq = AquiferParams::default();
        let default_hru = HruParams::default();
        let default_reach = ReachParams::default();

        for (i, hru) in self.hrus_params.iter().enumerate() {
            crate::schema::validate_params(hru, &default_aq, &default_reach)
                .map_err(|e| format!("HRU {i}: {e}"))?;
        }
        for (i, aq) in self.aquifer_params.iter().enumerate() {
            crate::schema::validate_params(&default_hru, aq, &default_reach)
                .map_err(|e| format!("Aquifer {i}: {e}"))?;
        }
        for (i, reach) in self.reach_params.iter().enumerate() {
            crate::schema::validate_params(&default_hru, &default_aq, reach)
                .map_err(|e| format!("Reach {i}: {e}"))?;
        }

        Ok(())
    }

    /// Compute total watershed outlet discharge in m³/s by summing all topological outlet reaches
    /// (reaches with `downstream[r] == None`). Falls back to the last reach if none are terminal.
    pub fn outlet_streamflow_m3_s(&self, reach_outflows: &[f64]) -> f64 {
        let mut has_outlet = false;
        let mut total = 0.0;
        for (r_idx, &q) in reach_outflows.iter().enumerate() {
            if self.network.downstream.get(r_idx).copied().flatten().is_none() {
                total += q;
                has_outlet = true;
            }
        }
        if has_outlet {
            total
        } else {
            reach_outflows.last().copied().unwrap_or(0.0)
        }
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
                    soil_moisture_fraction: smallvec![0.25; p.soil_layer_thickness_m.len().max(1)],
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

    /// Restore parameters and initial states from a template model while keeping scratch buffers allocated.
    pub fn reset_from_template(&mut self, template: &Self) {
        self.hrus_params.clone_from(&template.hrus_params);
        self.aquifer_params.clone_from(&template.aquifer_params);
        self.reach_params.clone_from(&template.reach_params);
        self.initial_hrus_state.clone_from(&template.initial_hrus_state);
        self.initial_aquifer_state.clone_from(&template.initial_aquifer_state);
        self.initial_reach_state.clone_from(&template.initial_reach_state);
        self.reset();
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

    /// Return canonical template configuration, parameters, and initial states for a model preset.
    /// Shared across lumped, distributed, gridded, and config-driven builders.
    pub fn preset_defaults(
        preset: crate::config::ModelPreset,
    ) -> (
        ModelConfig,
        HruParams,
        HruState,
        AquiferParams,
        AquiferState,
        ReachParams,
        ReachState,
    ) {
        let config = ModelConfig::from_preset(preset);
        let mut hru_p = HruParams::default();
        let mut reach_p = ReachParams::default();
        let mut reach_s = ReachState::default();
        let mut aq_p = AquiferParams::default();
        let mut aq_s = AquiferState::default();

        match preset {
            crate::config::ModelPreset::HecHms => {
                hru_p.soil_layer_thickness_m = smallvec![1.0];
                hru_p.soil_porosity = smallvec![0.40];
                hru_p.soil_field_capacity = smallvec![0.25];
                hru_p.soil_wilting_point = smallvec![0.12];
                hru_p.soil_residual_moisture = smallvec![0.04];
                hru_p.soil_ksat_m_s = smallvec![1.0e-5];
                hru_p.soil_brooks_corey_lambda = smallvec![0.25];
                hru_p.soil_van_genuchten_n = smallvec![1.45];
                hru_p.root_fractions = smallvec![1.0];
                hru_p.scs_curve_number = 80.0;
                hru_p.uh_lag_hours = 2.5;
                reach_p.muskingum_k_hours = 3.0;
                reach_p.muskingum_x = 0.2;
                reach_s.outflow_m3_s = 0.0;
                reach_s.storage_m3 = 0.0;
                reach_s.inflow_history_m3_s = vec![0.0; 50];
                aq_p.baseflow_k = 0.0;
                aq_s.storage_mm = 0.0;
                aq_s.deep_storage_mm = 0.0;
                aq_s.head_m = aq_p.bedrock_elevation_m;
            }
            crate::config::ModelPreset::Vic => {
                // 3 layers: thin surface, root zone, deep drainage layer
                hru_p.soil_layer_thickness_m = smallvec![0.10, 0.30, 1.50];
                hru_p.soil_porosity = smallvec![0.45, 0.43, 0.40];
                hru_p.soil_field_capacity = smallvec![0.30, 0.28, 0.25];
                hru_p.soil_wilting_point = smallvec![0.15, 0.14, 0.12];
                hru_p.soil_residual_moisture = smallvec![0.05, 0.05, 0.04];
                hru_p.soil_ksat_m_s = smallvec![1.5e-5, 8.0e-6, 4.0e-6];
                hru_p.soil_brooks_corey_lambda = smallvec![0.25, 0.25, 0.25];
                hru_p.soil_van_genuchten_n = smallvec![1.5, 1.45, 1.4];
                hru_p.root_fractions = smallvec![0.5, 0.3, 0.2];
                hru_p.vic_b_infilt = 0.20;
                hru_p.arno_d1 = 15.0;
                hru_p.arno_d2 = 0.60;
                hru_p.arno_d3 = 0.20;
                hru_p.arno_d4 = 2.0;
            }
            crate::config::ModelPreset::WrfHydro => {
                // Noah-MP 4-layer profile (total 2.0 m)
                hru_p.soil_layer_thickness_m = smallvec![0.10, 0.30, 0.60, 1.00];
                hru_p.soil_porosity = smallvec![0.43, 0.43, 0.41, 0.40];
                hru_p.soil_field_capacity = smallvec![0.28, 0.28, 0.26, 0.25];
                hru_p.soil_wilting_point = smallvec![0.14, 0.14, 0.12, 0.10];
                hru_p.soil_residual_moisture = smallvec![0.05, 0.05, 0.04, 0.04];
                hru_p.soil_ksat_m_s = smallvec![1.5e-5, 1.0e-5, 5.0e-6, 2.0e-6];
                hru_p.soil_brooks_corey_lambda = smallvec![0.25, 0.25, 0.25, 0.25];
                hru_p.soil_van_genuchten_n = smallvec![1.5, 1.45, 1.4, 1.35];
                hru_p.root_fractions = smallvec![0.35, 0.30, 0.25, 0.10];
                hru_p.noah_refkdt = 3.0;
                hru_p.tc_hours = 2.0;
                hru_p.clark_r_hours = 1.5;
                reach_p.manning_n = 0.035;
                aq_p.baseflow_k = 0.01;
                aq_p.baseflow_power = 1.5;
            }
            crate::config::ModelPreset::Swat => {
                // SWAT 4-layer agricultural soil profile
                hru_p.soil_layer_thickness_m = smallvec![0.05, 0.25, 0.70, 1.00];
                hru_p.soil_porosity = smallvec![0.44, 0.42, 0.40, 0.38];
                hru_p.soil_field_capacity = smallvec![0.30, 0.28, 0.26, 0.24];
                hru_p.soil_wilting_point = smallvec![0.15, 0.14, 0.12, 0.10];
                hru_p.soil_residual_moisture = smallvec![0.05, 0.05, 0.04, 0.04];
                hru_p.soil_ksat_m_s = smallvec![1.5e-5, 1.0e-5, 6.0e-6, 3.0e-6];
                hru_p.soil_brooks_corey_lambda = smallvec![0.25, 0.25, 0.25, 0.25];
                hru_p.soil_van_genuchten_n = smallvec![1.5, 1.45, 1.4, 1.35];
                hru_p.root_fractions = smallvec![0.30, 0.35, 0.25, 0.10];
                hru_p.scs_curve_number = 78.0;
                hru_p.swat_surlag = 4.0;
                hru_p.tc_hours = 3.0;
                hru_p.linear_interflow_k = 0.02;
                aq_p.baseflow_k = 0.048;
            }
            crate::config::ModelPreset::Topmodel => {
                hru_p.soil_layer_thickness_m = smallvec![0.20, 1.20];
                hru_p.soil_porosity = smallvec![0.45, 0.40];
                hru_p.soil_field_capacity = smallvec![0.32, 0.28];
                hru_p.soil_wilting_point = smallvec![0.15, 0.12];
                hru_p.soil_residual_moisture = smallvec![0.05, 0.04];
                hru_p.soil_ksat_m_s = smallvec![1.5e-5, 5.0e-6];
                hru_p.soil_brooks_corey_lambda = smallvec![0.25, 0.25];
                hru_p.soil_van_genuchten_n = smallvec![1.5, 1.4];
                hru_p.root_fractions = smallvec![0.6, 0.4];
                hru_p.topmodel_m = 0.035;
                hru_p.topmodel_ln_te = 2.5;
                hru_p.topmodel_ti_mean = 8.5;
            }
            crate::config::ModelPreset::Hbv => {
                hru_p.soil_layer_thickness_m = smallvec![0.30, 1.00];
                hru_p.soil_porosity = smallvec![0.45, 0.40];
                hru_p.soil_field_capacity = smallvec![0.32, 0.28];
                hru_p.soil_wilting_point = smallvec![0.15, 0.12];
                hru_p.soil_residual_moisture = smallvec![0.05, 0.04];
                hru_p.soil_ksat_m_s = smallvec![1.5e-5, 5.0e-6];
                hru_p.soil_brooks_corey_lambda = smallvec![0.25, 0.25];
                hru_p.soil_van_genuchten_n = smallvec![1.5, 1.4];
                hru_p.root_fractions = smallvec![0.6, 0.4];
                hru_p.hbv_beta = 2.0;
                hru_p.snow_melt_factor_mm_c_d = 3.5;
                hru_p.linear_interflow_k = 0.05;
                aq_p.baseflow_k = 0.02;
            }
            crate::config::ModelPreset::WflowSbm => {
                hru_p.soil_layer_thickness_m = smallvec![0.05, 0.05, 0.30, 0.80];
                hru_p.soil_porosity = smallvec![0.45, 0.43, 0.41, 0.39];
                hru_p.soil_field_capacity = smallvec![0.30, 0.28, 0.26, 0.24];
                hru_p.soil_wilting_point = smallvec![0.15, 0.14, 0.12, 0.10];
                hru_p.soil_residual_moisture = smallvec![0.05, 0.05, 0.04, 0.04];
                hru_p.soil_ksat_m_s = smallvec![1.5e-5, 1.0e-5, 5.0e-6, 2.0e-6];
                hru_p.soil_brooks_corey_lambda = smallvec![0.25, 0.25, 0.25, 0.25];
                hru_p.soil_van_genuchten_n = smallvec![1.5, 1.45, 1.4, 1.35];
                hru_p.root_fractions = smallvec![0.35, 0.30, 0.25, 0.10];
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
            soil_moisture_fraction: smallvec![0.25; num_layers],
            ..Default::default()
        };

        (config, hru_p, hru_s, aq_p, aq_s, reach_p, reach_s)
    }

    /// Create a single-catchment model initialized with literature-standard parameters for a model preset.
    pub fn from_preset(preset: crate::config::ModelPreset) -> Self {
        let (config, hru_p, hru_s, aq_p, aq_s, reach_p, reach_s) = Self::preset_defaults(preset);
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

    /// Advance model by one timestep dt using the configured default thread budget.
    pub fn step(&mut self, forcings: &[Forcing]) -> StepOutput {
        self.step_with_threads(forcings, None)
    }

    /// Advance model by one timestep dt under an explicit thread count (`None` = default).
    pub fn step_with_threads(&mut self, forcings: &[Forcing], num_threads: Option<usize>) -> StepOutput {
        self.step_with_view(&forcings, num_threads)
    }

    /// Advance model by one timestep dt reading forcings directly from a zero-copy `ForcingView`.
    pub fn step_with_view<V: ForcingView>(&mut self, view: &V, num_threads: Option<usize>) -> StepOutput {
        with_thread_pool(num_threads, || self.step_core(view, None, true).0)
    }

    /// Core timestep execution. Reuses `self.scratch`, reads directly from zero-copy `ForcingView`,
    /// parallelizes independent HRU/aquifer/reach level sets across Rayon workers when above threshold,
    /// and skips per-HRU output Vec allocations when `collect_hru_outputs == false`.
    fn step_core<V: ForcingView>(
        &mut self,
        view: &V,
        initial_storage_override: Option<f64>,
        collect_hru_outputs: bool,
    ) -> (StepOutput, f64, f64, f64) {
        let dt = self.config.dt_seconds;
        let initial_storage_m3 = initial_storage_override.unwrap_or_else(|| self.total_storage_m3());

        let n_hru = self.hrus_params.len();
        let n_aq = self.aquifer_params.len();
        let n_reach = self.reach_params.len();

        let has_overland = self.network.overland_downstream.is_some();
        self.scratch.prepare(n_hru, n_aq, n_reach, has_overland);

        let mut total_precip_m3 = 0.0;
        let mut external_inflow_m3 = 0.0;
        let mut total_et_m3 = 0.0;
        let mut deep_leakage_m3 = 0.0;
        let mut diversion_outflow_m3 = 0.0;

        // 1. Step HRUs across columns
        let config = self.config;

        // Determine current month index (0..11) from forcing calendar month or elapsed model time
        let month_idx = if let Some(m) = view.first_month() {
            (m.clamp(1, 12) - 1) as usize
        } else {
            let day_of_year = (self.elapsed_seconds / 86400.0) % 365.25;
            (day_of_year / 30.4375) as usize % 12
        };
        self.elapsed_seconds += dt;

        if !has_overland {
            // Fast path: all HRU columns are completely independent
            if should_parallelize(n_hru, PAR_HRU_THRESHOLD) {
                let hrus_params = &self.hrus_params;
                let hrus_state = &mut self.hrus_state;
                let hrus_fluxes = &mut self.hrus_fluxes;
                let lat_interflow = &mut self.scratch.hru_lateral_interflow_mm;
                let deep_rech = &mut self.scratch.hru_deep_recharge_mm;
                let non_irrig = &mut self.scratch.hru_non_irrig_demands;
                let totals = &mut self.scratch.hru_step_totals;

                hrus_params
                    .par_iter()
                    .zip(hrus_state.par_iter_mut())
                    .zip(hrus_fluxes.par_iter_mut())
                    .zip(lat_interflow.par_iter_mut())
                    .zip(deep_rech.par_iter_mut())
                    .zip(non_irrig.par_iter_mut())
                    .zip(totals.par_iter_mut())
                    .enumerate()
                    .for_each(|(i, ((((((params, state), fluxes), interflow_out), rech_out), ni_out), tot_out))| {
                        let raw_forcing = view.forcing_for(i);
                        let res = step_single_hru(
                            &raw_forcing,
                            params,
                            state,
                            fluxes,
                            config,
                            dt,
                            month_idx,
                            0.0,
                        );
                        *rech_out = res.deep_recharge_mm;
                        *interflow_out = res.interflow_mm;
                        *ni_out = (res.non_irrig_gross_mm, res.non_irrig_ret_frac);
                        *tot_out = (res.precip_m3, res.et_m3, res.external_inflow_m3);
                    });

                // Deterministic index-order reduction (bit-for-bit identical to 1-thread run)
                for &(p_m3, et_m3, ext_m3) in &self.scratch.hru_step_totals {
                    total_precip_m3 += p_m3;
                    total_et_m3 += et_m3;
                    external_inflow_m3 += ext_m3;
                }
            } else {
                for i in 0..n_hru {
                    let raw_forcing = view.forcing_for(i);
                    let res = step_single_hru(
                        &raw_forcing,
                        &self.hrus_params[i],
                        &mut self.hrus_state[i],
                        &mut self.hrus_fluxes[i],
                        config,
                        dt,
                        month_idx,
                        0.0,
                    );
                    total_precip_m3 += res.precip_m3;
                    total_et_m3 += res.et_m3;
                    external_inflow_m3 += res.external_inflow_m3;
                    self.scratch.hru_deep_recharge_mm[i] = res.deep_recharge_mm;
                    self.scratch.hru_lateral_interflow_mm[i] = res.interflow_mm;
                    self.scratch.hru_non_irrig_demands[i] =
                        (res.non_irrig_gross_mm, res.non_irrig_ret_frac);
                }
            }
        } else if let Some(ref ov_levels) = self.network.overland_level_sets {
            // D8 overland cascade: parallelize across independent HRUs within each topological wave
            let down_list = self.network.overland_downstream.as_ref().unwrap();
            for level in ov_levels {
                if should_parallelize(level.len(), PAR_HRU_THRESHOLD) {
                    let hrus_params = &self.hrus_params;
                    let runon = &self.scratch.hru_runon_mm;
                    let state_refs = disjoint_mut_refs(&mut self.hrus_state, level);
                    let flux_refs = disjoint_mut_refs(&mut self.hrus_fluxes, level);

                    let level_results: Vec<HruColumnResult> = level
                        .par_iter()
                        .zip(state_refs.into_par_iter())
                        .zip(flux_refs.into_par_iter())
                        .map(|((&i, state), fluxes)| {
                            let raw_forcing = view.forcing_for(i);
                            step_single_hru(
                                &raw_forcing,
                                &hrus_params[i],
                                state,
                                fluxes,
                                config,
                                dt,
                                month_idx,
                                runon[i],
                            )
                        })
                        .collect();

                    // Deterministic reduction and downslope run-on scatter
                    for (&i, res) in level.iter().zip(level_results.iter()) {
                        total_precip_m3 += res.precip_m3;
                        total_et_m3 += res.et_m3;
                        external_inflow_m3 += res.external_inflow_m3;
                        self.scratch.hru_deep_recharge_mm[i] = res.deep_recharge_mm;
                        self.scratch.hru_lateral_interflow_mm[i] = res.interflow_mm;
                        self.scratch.hru_non_irrig_demands[i] =
                            (res.non_irrig_gross_mm, res.non_irrig_ret_frac);

                        if let Some(down_hru) = down_list.get(i).copied().flatten() {
                            if down_hru < n_hru {
                                let vol_m3 =
                                    res.transformed_runoff_mm * 1e-3 * self.hrus_params[i].area_m2;
                                let down_area = self.hrus_params[down_hru].area_m2.max(1.0);
                                self.scratch.hru_runon_mm[down_hru] +=
                                    (vol_m3 / down_area) * 1000.0;
                            }
                        }
                    }
                } else {
                    for &i in level {
                        let raw_forcing = view.forcing_for(i);
                        let res = step_single_hru(
                            &raw_forcing,
                            &self.hrus_params[i],
                            &mut self.hrus_state[i],
                            &mut self.hrus_fluxes[i],
                            config,
                            dt,
                            month_idx,
                            self.scratch.hru_runon_mm[i],
                        );
                        total_precip_m3 += res.precip_m3;
                        total_et_m3 += res.et_m3;
                        external_inflow_m3 += res.external_inflow_m3;
                        self.scratch.hru_deep_recharge_mm[i] = res.deep_recharge_mm;
                        self.scratch.hru_lateral_interflow_mm[i] = res.interflow_mm;
                        self.scratch.hru_non_irrig_demands[i] =
                            (res.non_irrig_gross_mm, res.non_irrig_ret_frac);

                        if let Some(down_hru) = down_list.get(i).copied().flatten() {
                            if down_hru < n_hru {
                                let vol_m3 =
                                    res.transformed_runoff_mm * 1e-3 * self.hrus_params[i].area_m2;
                                let down_area = self.hrus_params[down_hru].area_m2.max(1.0);
                                self.scratch.hru_runon_mm[down_hru] +=
                                    (vol_m3 / down_area) * 1000.0;
                            }
                        }
                    }
                }
            }
        } else {
            // Fallback for legacy deserialized states without overland_level_sets
            for order_pos in 0..n_hru {
                let i = self
                    .network
                    .overland_topo_order
                    .as_ref()
                    .map(|o| o[order_pos])
                    .unwrap_or(order_pos);
                let raw_forcing = view.forcing_for(i);
                let res = step_single_hru(
                    &raw_forcing,
                    &self.hrus_params[i],
                    &mut self.hrus_state[i],
                    &mut self.hrus_fluxes[i],
                    config,
                    dt,
                    month_idx,
                    self.scratch.hru_runon_mm[i],
                );
                total_precip_m3 += res.precip_m3;
                total_et_m3 += res.et_m3;
                external_inflow_m3 += res.external_inflow_m3;
                self.scratch.hru_deep_recharge_mm[i] = res.deep_recharge_mm;
                self.scratch.hru_lateral_interflow_mm[i] = res.interflow_mm;
                self.scratch.hru_non_irrig_demands[i] =
                    (res.non_irrig_gross_mm, res.non_irrig_ret_frac);

                if let Some(ref down_list) = self.network.overland_downstream {
                    if let Some(down_hru) = down_list.get(i).copied().flatten() {
                        if down_hru < n_hru {
                            let vol_m3 =
                                res.transformed_runoff_mm * 1e-3 * self.hrus_params[i].area_m2;
                            let down_area = self.hrus_params[down_hru].area_m2.max(1.0);
                            self.scratch.hru_runon_mm[down_hru] += (vol_m3 / down_area) * 1000.0;
                        }
                    }
                }
            }
        }

        // Abstract non-irrigation water demands from local aquifer storage (booking consumptive use
        // as diversion_outflow_m3 and routing return flow back to the reach).
        if n_aq > 0 {
            for i in 0..n_hru {
                let (gross_mm, ret_frac) = self.scratch.hru_non_irrig_demands[i];
                if gross_mm <= 0.0 {
                    continue;
                }
                let aq_idx = if n_aq == n_hru {
                    i
                } else {
                    self.network
                        .hru_to_reach
                        .get(i)
                        .and_then(|&(r_idx, _)| self.reach_params.get(r_idx))
                        .and_then(|rp| rp.connected_aquifer_idx)
                        .unwrap_or(i.min(n_aq - 1))
                        .min(n_aq - 1)
                };
                let hru_area = self.hrus_params[i].area_m2.max(1.0);
                let aq_area = self.aquifer_params[aq_idx].area_m2.max(1.0);
                let sy = self.aquifer_params[aq_idx].specific_yield.clamp(0.01, 0.50);
                let gross_m3 = gross_mm * 1e-3 * hru_area;
                let avail_m3 = self.aquifer_state[aq_idx].storage_mm * 1e-3 * aq_area;
                let abstracted_m3 = gross_m3.min(avail_m3).max(0.0);
                if abstracted_m3 > 0.0 {
                    let delta_aq_mm = (abstracted_m3 / aq_area) * 1000.0;
                    self.aquifer_state[aq_idx].storage_mm -= delta_aq_mm;
                    self.aquifer_state[aq_idx].head_m -= (delta_aq_mm * 1e-3) / sy;

                    let return_m3 = abstracted_m3 * ret_frac;
                    let consumed_m3 = abstracted_m3 - return_m3;
                    diversion_outflow_m3 += consumed_m3;
                    let ret_mm = (return_m3 / hru_area) * 1000.0;
                    self.hrus_fluxes[i].return_flow_mm = ret_mm;
                    self.scratch.hru_lateral_interflow_mm[i] += ret_mm;
                }
            }
        }

        // 2. Step Aquifers
        if n_aq == n_hru {
            // 1:1 HRU-to-Aquifer mapping
            for (i, &rech_mm) in self.scratch.hru_deep_recharge_mm.iter().enumerate() {
                self.scratch.aquifer_recharge_vol_m3[i] =
                    rech_mm * 1e-3 * self.hrus_params[i].area_m2;
            }
        } else {
            // Aggregate sub-grid HRU land cover tiles to connected reach's aquifer
            for (hru_idx, &(reach_idx, weight)) in self.network.hru_to_reach.iter().enumerate() {
                if hru_idx < n_hru && reach_idx < n_reach {
                    let target_aq = self.reach_params[reach_idx]
                        .connected_aquifer_idx
                        .unwrap_or(reach_idx.min(n_aq - 1));
                    if target_aq < n_aq {
                        let rech_m3 = self.scratch.hru_deep_recharge_mm[hru_idx]
                            * 1e-3
                            * self.hrus_params[hru_idx].area_m2
                            * weight;
                        self.scratch.aquifer_recharge_vol_m3[target_aq] += rech_m3;
                    }
                }
            }
        }

        if n_aq <= n_hru && should_parallelize(n_aq, PAR_HRU_THRESHOLD) {
            let aq_params = &self.aquifer_params;
            let aq_state = &mut self.aquifer_state;
            let aq_fluxes = &mut self.aquifer_fluxes;
            let hru_state = &mut self.hrus_state[..n_aq];
            let hru_params = &self.hrus_params[..n_aq];
            let hru_fluxes = &mut self.hrus_fluxes[..n_aq];
            let aq_rech = &self.scratch.aquifer_recharge_vol_m3;
            let aq_bf = &mut self.scratch.aquifer_baseflow_m3_s;
            let aq_leak = &mut self.scratch.aquifer_leakage_m3;

            aq_params
                .par_iter()
                .zip(aq_state.par_iter_mut())
                .zip(aq_fluxes.par_iter_mut())
                .zip(hru_state.par_iter_mut())
                .zip(hru_params.par_iter())
                .zip(hru_fluxes.par_iter_mut())
                .zip(aq_rech.par_iter())
                .zip(aq_bf.par_iter_mut())
                .zip(aq_leak.par_iter_mut())
                .for_each(
                    |(
                        (((((((aq_p, aq_s), aq_f), soil_s), soil_p), hru_f), &rech_vol), bf_out),
                        leak_out,
                    )| {
                        let recharge = if aq_p.area_m2 > 0.0 {
                            (rech_vol / aq_p.area_m2) * 1e3
                        } else {
                            0.0
                        };
                        let fluxes = step_aquifer_column(
                            aq_s,
                            aq_p,
                            recharge,
                            soil_s,
                            soil_p,
                            config.groundwater,
                            dt,
                        );
                        hru_f.leakage_mm = fluxes.leakage_mm;
                        *leak_out = fluxes.leakage_mm * 1e-3 * aq_p.area_m2;
                        let q_baseflow_m3 =
                            (fluxes.baseflow_mm + fluxes.karst_conduit_flow_mm) * 1e-3 * aq_p.area_m2;
                        *bf_out = q_baseflow_m3 / dt;
                        *aq_f = fluxes;
                    },
                );

            for &leak_m3 in &self.scratch.aquifer_leakage_m3 {
                deep_leakage_m3 += leak_m3;
            }
        } else {
            for i in 0..n_aq {
                let aq_p = &self.aquifer_params[i];
                let recharge = if aq_p.area_m2 > 0.0 {
                    (self.scratch.aquifer_recharge_vol_m3[i] / aq_p.area_m2) * 1e3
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
                let q_baseflow_m3 =
                    (fluxes.baseflow_mm + fluxes.karst_conduit_flow_mm) * 1e-3 * aq_p.area_m2;
                self.scratch.aquifer_baseflow_m3_s[i] = q_baseflow_m3 / dt;
                self.aquifer_fluxes[i] = fluxes;
            }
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
        for (hru_idx, &(reach_idx, weight)) in self.network.hru_to_reach.iter().enumerate() {
            if hru_idx < n_hru && reach_idx < n_reach {
                let has_overland_downstream = self
                    .network
                    .overland_downstream
                    .as_ref()
                    .and_then(|downs| downs.get(hru_idx).copied().flatten())
                    .is_some();

                let overland_runoff_to_reach = if has_overland_downstream {
                    0.0
                } else {
                    self.hrus_fluxes[hru_idx].transformed_runoff_mm
                };

                let area_m2 = self.hrus_params[hru_idx].area_m2;
                let runoff_m3 = (overland_runoff_to_reach
                    + self.scratch.hru_lateral_interflow_mm[hru_idx])
                    * 1e-3
                    * area_m2;
                self.scratch.reach_lateral_inflows_m3_s[reach_idx] += (runoff_m3 / dt) * weight;
            }
        }

        // Add groundwater baseflow to connected reach
        for (i, &q_gw) in self.scratch.aquifer_baseflow_m3_s.iter().enumerate() {
            let r_idx = if n_aq == n_hru && i < self.network.hru_to_reach.len() {
                self.network.hru_to_reach[i].0.min(n_reach - 1)
            } else {
                self.reach_params
                    .iter()
                    .position(|rp| rp.connected_aquifer_idx == Some(i))
                    .unwrap_or_else(|| i.min(n_reach - 1))
            };
            self.scratch.reach_lateral_inflows_m3_s[r_idx] += q_gw;
        }

        // Inject optional external reach boundary inflows (observed gauges, transbasin imports,
        // or upstream sub-basin hydrographs from distributed cluster execution)
        for r_idx in 0..n_reach {
            let q_ext = view.reach_boundary_inflow(r_idx).max(0.0);
            if q_ext > 0.0 {
                self.scratch.upstream_inflows_m3_s[r_idx] += q_ext;
                external_inflow_m3 += q_ext * dt;
            }
        }

        // Execute Reach Routing in Topological Level-Set Order (parallelized across independent reaches per level)
        let mut outlet_flow_m3 = 0.0;

        for level in &self.network.level_sets {
            // Step 3a: Stream-aquifer exchange & optional reservoir direct atmospheric flux in level order
            self.scratch.level_stream_aq_m3_s.clear();
            self.scratch.level_stream_aq_m3_s.reserve(level.len());
            self.scratch.level_direct_atm_m3.clear();
            self.scratch.level_direct_atm_m3.reserve(level.len());
            for &reach_idx in level {
                let r_params = &self.reach_params[reach_idx];
                let u_inflow = self.scratch.upstream_inflows_m3_s[reach_idx];
                let lat_inflow = self.scratch.reach_lateral_inflows_m3_s[reach_idx];
                let reach_inflow_vol_m3 = (u_inflow + lat_inflow) * dt;

                let stream_aq_exchange_m3_s = if let Some(aq_idx) = r_params.connected_aquifer_idx {
                    if aq_idx < n_aq {
                        step_stream_aquifer_exchange(
                            &mut self.aquifer_state[aq_idx],
                            &self.aquifer_params[aq_idx],
                            &self.reach_state[reach_idx],
                            r_params,
                            reach_inflow_vol_m3,
                            config.stream_aquifer,
                            dt,
                        )
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                self.scratch.level_stream_aq_m3_s.push(stream_aq_exchange_m3_s);

                // Optional direct lake precipitation and open-water evaporation for reservoirs
                let routing_opt = r_params.routing_override.unwrap_or(config.routing);
                let direct_atm_m3 = if routing_opt == crate::config::RoutingOption::LevelPoolReservoir
                    && r_params.reservoir_direct_atmosphere
                    && r_params.reservoir_area_m2 > 0.0
                {
                    let rep_hru = reach_idx.min(n_hru - 1);
                    let f = view.forcing_for(rep_hru);
                    let lake_precip_m3 = f.precip_mm.max(0.0) * 1e-3 * r_params.reservoir_area_m2;
                    let pot_evap_mm = self.hrus_fluxes[rep_hru].pet_mm.max(0.0);
                    let pot_evap_m3 = pot_evap_mm * 1e-3 * r_params.reservoir_area_m2;
                    let avail_lake_m3 = (self.reach_state[reach_idx].storage_m3
                        + (u_inflow + lat_inflow + stream_aq_exchange_m3_s) * dt
                        + lake_precip_m3)
                        .max(0.0);
                    let actual_evap_m3 = pot_evap_m3.min(avail_lake_m3);
                    total_precip_m3 += lake_precip_m3;
                    total_et_m3 += actual_evap_m3;
                    lake_precip_m3 - actual_evap_m3
                } else {
                    0.0
                };
                self.scratch.level_direct_atm_m3.push(direct_atm_m3);
            }

            // Step 3b: Reach routing across independent reaches in this level
            if should_parallelize(level.len(), PAR_REACH_THRESHOLD) {
                let reach_params = &self.reach_params;
                let u_inflows = &self.scratch.upstream_inflows_m3_s;
                let lat_inflows = &self.scratch.reach_lateral_inflows_m3_s;
                let saq = &self.scratch.level_stream_aq_m3_s;
                let atm = &self.scratch.level_direct_atm_m3;
                let r_state_refs = disjoint_mut_refs(&mut self.reach_state, level);
                let r_flux_refs = disjoint_mut_refs(&mut self.reach_fluxes, level);

                level
                    .par_iter()
                    .enumerate()
                    .zip(r_state_refs.into_par_iter())
                    .zip(r_flux_refs.into_par_iter())
                    .for_each(|(((pos, &reach_idx), r_state), r_flux)| {
                        let r_params = &reach_params[reach_idx];
                        let routing_opt = r_params.routing_override.unwrap_or(config.routing);
                        *r_flux = step_reach_routing_controlled(
                            r_state,
                            r_params,
                            u_inflows[reach_idx],
                            lat_inflows[reach_idx],
                            saq[pos],
                            routing_opt,
                            dt,
                            month_idx,
                            view.reach_diversion(reach_idx),
                            view.reach_prescribed_release(reach_idx),
                            atm[pos],
                        );
                    });
            } else {
                for (pos, &reach_idx) in level.iter().enumerate() {
                    let r_params = &self.reach_params[reach_idx];
                    let r_state = &mut self.reach_state[reach_idx];
                    let routing_opt = r_params.routing_override.unwrap_or(config.routing);
                    self.reach_fluxes[reach_idx] = step_reach_routing_controlled(
                        r_state,
                        r_params,
                        self.scratch.upstream_inflows_m3_s[reach_idx],
                        self.scratch.reach_lateral_inflows_m3_s[reach_idx],
                        self.scratch.level_stream_aq_m3_s[pos],
                        routing_opt,
                        dt,
                        month_idx,
                        view.reach_diversion(reach_idx),
                        view.reach_prescribed_release(reach_idx),
                        self.scratch.level_direct_atm_m3[pos],
                    );
                }
            }

            // Step 3c: Deterministic outflow & diversion propagation to downstream reaches
            for &reach_idx in level {
                let fluxes = &self.reach_fluxes[reach_idx];
                let r_params = &self.reach_params[reach_idx];

                if let Some(down_idx) = self.network.downstream[reach_idx] {
                    self.scratch.upstream_inflows_m3_s[down_idx] += fluxes.outflow_m3_s;
                } else {
                    outlet_flow_m3 += fluxes.outflow_m3_s * dt;
                }

                if fluxes.diverted_outflow_m3_s > 0.0 {
                    if let Some(div_target) = r_params.diversion_target_reach {
                        if div_target < n_reach {
                            self.scratch.upstream_inflows_m3_s[div_target] +=
                                fluxes.diverted_outflow_m3_s;
                        } else {
                            diversion_outflow_m3 += fluxes.diverted_outflow_m3_s * dt;
                        }
                    } else {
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

        let mut swe_sum = 0.0;
        let mut sm_total_sum = 0.0;
        let mut hru_sm = if collect_hru_outputs {
            Vec::with_capacity(n_hru)
        } else {
            Vec::new()
        };
        for (p, s) in self.hrus_params.iter().zip(&self.hrus_state) {
            swe_sum += s.swe_mm;
            let mut thick_sum = 0.0;
            let mut sm_sum = 0.0;
            for (layer_i, &th) in p.soil_layer_thickness_m.iter().enumerate() {
                let theta = s.soil_moisture_fraction.get(layer_i).copied().unwrap_or(0.0);
                sm_sum += theta * th;
                thick_sum += th;
            }
            let mean_col_sm = if thick_sum > 0.0 { sm_sum / thick_sum } else { 0.0 };
            sm_total_sum += mean_col_sm;
            if collect_hru_outputs {
                hru_sm.push(mean_col_sm);
            }
        }
        let inv_n = 1.0 / (n_hru.max(1) as f64);
        let mean_swe_mm = swe_sum * inv_n;
        let mean_soil_moisture = sm_total_sum * inv_n;

        let step_out = if collect_hru_outputs {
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
        } else {
            StepOutput {
                reach_outflow_m3_s: self.reach_fluxes.iter().map(|f| f.outflow_m3_s).collect(),
                hru_surface_runoff_mm: Vec::new(),
                hru_overland_flow_mm: Vec::new(),
                hru_overland_storage_mm: Vec::new(),
                hru_et_mm: Vec::new(),
                hru_swe_mm: Vec::new(),
                hru_soil_moisture: Vec::new(),
                hru_recharge_mm: Vec::new(),
                aquifer_head_m: Vec::new(),
                mass_balance: report,
            }
        };

        (step_out, final_storage_m3, mean_swe_mm, mean_soil_moisture)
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
        fill_forcings: F,
    ) -> SimulationOutput
    where
        F: FnMut(usize, &mut Vec<Forcing>) + Send,
    {
        self.run_with_options_threaded(t_steps, return_grids, None, fill_forcings)
    }

    /// Run full simulation with optional HRU spatial grid collection and explicit thread budget.
    pub fn run_with_options_threaded<F>(
        &mut self,
        t_steps: usize,
        return_grids: bool,
        num_threads: Option<usize>,
        mut fill_forcings: F,
    ) -> SimulationOutput
    where
        F: FnMut(usize, &mut Vec<Forcing>) + Send,
    {
        let mut step_forcings = Vec::with_capacity(self.hrus_params.len());
        self.run_with_step_runner(t_steps, return_grids, num_threads, |model, t, prev_storage| {
            fill_forcings(t, &mut step_forcings);
            let slice: &[Forcing] = &step_forcings;
            model.step_core(&slice, prev_storage, return_grids)
        })
    }

    /// Run full simulation reading directly from zero-copy per-step `ForcingView`s (no `Vec<Forcing>` copy).
    pub fn run_with_view_threaded<V, F>(
        &mut self,
        t_steps: usize,
        return_grids: bool,
        num_threads: Option<usize>,
        make_view: F,
    ) -> SimulationOutput
    where
        V: ForcingView,
        F: Fn(usize) -> V + Send + Sync,
    {
        self.run_with_step_runner(t_steps, return_grids, num_threads, |model, t, prev_storage| {
            let view = make_view(t);
            model.step_core(&view, prev_storage, return_grids)
        })
    }

    fn run_with_step_runner<R>(
        &mut self,
        t_steps: usize,
        return_grids: bool,
        num_threads: Option<usize>,
        mut step_fn: R,
    ) -> SimulationOutput
    where
        R: FnMut(&mut Self, usize, Option<f64>) -> (StepOutput, f64, f64, f64) + Send,
    {
        with_thread_pool(num_threads, || {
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

            let mut prev_storage_m3: Option<f64> = None;

            for t in 0..t_steps {
                let (out, final_storage_m3, swe_avg, sm_avg) = step_fn(self, t, prev_storage_m3);
                prev_storage_m3 = Some(final_storage_m3);

                cumulative_balance_error_m3 += out.mass_balance.balance_error_m3;
                external_inflow_m3 += out.mass_balance.external_inflow_m3;
                diversion_outflow_m3 += out.mass_balance.diversion_outflow_m3;
                deep_leakage_m3 += out.mass_balance.deep_leakage_m3;

                let outlet_q = self.outlet_streamflow_m3_s(&out.reach_outflow_m3_s);
                outlet_flow_m3_s.push(outlet_q);
                streamflow_m3_s.push(out.reach_outflow_m3_s);
                mean_swe_mm.push(swe_avg);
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
        })
    }

    /// Set a scalar parameter by name (supports optional `_<idx>` suffix for subbasin/aquifer/reach index).
    pub fn set_param(&mut self, name: &str, val: f64) -> Result<(), String> {
        if !val.is_finite() {
            return Err(format!("Parameter '{name}' value must be finite, got {val}"));
        }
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
                if val <= 0.0 {
                    return Err(format!("area_m2 must be strictly positive, got {val}"));
                }
                if let Some(i) = target_idx {
                    let mut hit = false;
                    if let Some(hru) = self.hrus_params.get_mut(i) {
                        hru.area_m2 = val;
                        hit = true;
                    }
                    if let Some(aq) = self.aquifer_params.get_mut(i) {
                        aq.area_m2 = val;
                        hit = true;
                    }
                    if !hit {
                        return Err(format!("Index {i} out of bounds for parameter '{base_name}'"));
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
                let s_val = val.max(0.0);
                if let Some(i) = target_idx {
                    if let Some(aq) = self.aquifer_state.get_mut(i) {
                        let sy = self.aquifer_params[i].specific_yield.clamp(0.01, 0.50);
                        let head = self.aquifer_params[i].bedrock_elevation_m + (s_val * 1e-3) / sy;
                        aq.storage_mm = s_val;
                        aq.deep_storage_mm = s_val * 0.5;
                        aq.head_m = head;
                        if let Some(aq_init) = self.initial_aquifer_state.get_mut(i) {
                            aq_init.storage_mm = s_val;
                            aq_init.deep_storage_mm = s_val * 0.5;
                            aq_init.head_m = head;
                        }
                    } else {
                        return Err(format!("Index {i} out of bounds for parameter '{base_name}'"));
                    }
                } else {
                    for i in 0..self.aquifer_state.len() {
                        let sy = self.aquifer_params[i].specific_yield.clamp(0.01, 0.50);
                        let head = self.aquifer_params[i].bedrock_elevation_m + (s_val * 1e-3) / sy;
                        self.aquifer_state[i].storage_mm = s_val;
                        self.aquifer_state[i].deep_storage_mm = s_val * 0.5;
                        self.aquifer_state[i].head_m = head;
                        if let Some(aq_init) = self.initial_aquifer_state.get_mut(i) {
                            aq_init.storage_mm = s_val;
                            aq_init.deep_storage_mm = s_val * 0.5;
                            aq_init.head_m = head;
                        }
                    }
                }
                return Ok(());
            }
            "initial_reach_flow_m3_s" => {
                if let Some(i) = target_idx {
                    if let Some(r) = self.reach_state.get_mut(i) {
                        r.outflow_m3_s = val;
                        r.inflow_history_m3_s = vec![val; 50];
                        if let Some(r_init) = self.initial_reach_state.get_mut(i) {
                            r_init.outflow_m3_s = val;
                            r_init.inflow_history_m3_s = vec![val; 50];
                        }
                    } else {
                        return Err(format!("Index {i} out of bounds for parameter '{base_name}'"));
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
                let s_val = val.max(0.0);
                if let Some(i) = target_idx {
                    if let Some(r) = self.reach_state.get_mut(i) {
                        r.storage_m3 = s_val;
                        if let Some(r_init) = self.initial_reach_state.get_mut(i) {
                            r_init.storage_m3 = s_val;
                        }
                    } else {
                        return Err(format!("Index {i} out of bounds for parameter '{base_name}'"));
                    }
                } else {
                    for r in &mut self.reach_state {
                        r.storage_m3 = s_val;
                    }
                    for r_init in &mut self.initial_reach_state {
                        r_init.storage_m3 = s_val;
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
            if !matched {
                // Distinguish out-of-bounds index on a known parameter from an unknown parameter name
                let known_hru = self.hrus_params.first().map(|p| p.get_scalar_param(base_name).is_some()).unwrap_or(false);
                let known_aq = self.aquifer_params.first().map(|p| p.get_scalar_param(base_name).is_some()).unwrap_or(false);
                let known_reach = self.reach_params.first().map(|p| p.get_scalar_param(base_name).is_some()).unwrap_or(false);
                if known_hru || known_aq || known_reach {
                    return Err(format!("Index {i} out of bounds for parameter '{base_name}'"));
                }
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
        if values.iter().any(|v| !v.is_finite()) {
            return Err(format!("Vector parameter '{name}' contains non-finite values"));
        }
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

        let mut total_external = 0.0;
        for _ in 0..5 {
            let out = model.step(&[forcing.clone()]);
            total_external += out.mass_balance.external_inflow_m3;
            assert!(out.mass_balance.diversion_outflow_m3 > 0.0);
            assert!(out.mass_balance.deep_leakage_m3 > 0.0);
            assert!(
                out.mass_balance.balance_error_m3 < 1e-4,
                "Open-boundary mass error: {}",
                out.mass_balance.balance_error_m3
            );
        }
        assert!(total_external > 0.0, "Expected paddy irrigation external inflow");

        model.reset();
        assert_eq!(model.hrus_state[0].soil_moisture_fraction.len(), 4);
        assert!((model.aquifer_state[0].storage_mm - 120.0).abs() < 1e-10);
        assert_eq!(model.elapsed_seconds, 0.0);
    }

    #[test]
    fn test_gaining_stream_aquifer_reaches_muskingum_outflow() {
        let mut cfg = ModelConfig::default();
        cfg.routing = crate::config::RoutingOption::MuskingumCunge;
        cfg.stream_aquifer = crate::config::StreamAquiferOption::RiverbedConductance;
        cfg.groundwater = crate::config::GroundwaterOption::KarstDualPorosity;

        let mut rp = ReachParams::default();
        rp.connected_aquifer_idx = Some(0);
        rp.bed_elevation_m = 485.0;
        rp.bed_conductance_m2_s = 0.2;

        let mut ap = AquiferParams::default();
        ap.baseflow_k = 0.0;
        ap.karst_conduit_k = 0.0;
        let mut aq_s = AquiferState::default();
        aq_s.storage_mm = 500.0;
        aq_s.head_m = 495.0;

        let mut rs = ReachState::default();
        rs.outflow_m3_s = 0.0;
        rs.storage_m3 = 0.0;
        rs.inflow_history_m3_s = vec![0.0; 50];

        let mut hp = HruParams::default();
        hp.arno_d1 = 0.0;
        let mut model = DripModel::new(
            cfg,
            vec![hp],
            vec![HruState::default()],
            vec![ap],
            vec![aq_s],
            Vec::new(),
            vec![rp],
            vec![rs],
            ReachNetwork::single_reach(1),
        )
        .unwrap();

        let head_before = model.aquifer_state[0].head_m;
        let dry = Forcing { precip_mm: 0.0, temp_c: 10.0, ..Default::default() };
        let out = model.step(&[dry]);
        assert!(out.reach_outflow_m3_s[0] > 0.0, "Gaining exchange must enter Muskingum-Cunge outflow");
        assert!(model.aquifer_state[0].head_m < head_before, "Aquifer head must drop after gaining exchange");
        assert!(out.mass_balance.balance_error_m3 < 1e-4);
    }

    #[test]
    fn test_capillary_rise_conservation_with_mismatched_areas() {
        let mut cfg = ModelConfig::default();
        cfg.groundwater = crate::config::GroundwaterOption::UnconfinedWaterTable;

        let mut hp = HruParams::default();
        hp.area_m2 = 500_000.0;
        let mut ap = AquiferParams::default();
        ap.area_m2 = 2_000_000.0;
        ap.ground_elevation_m = 500.0;
        ap.bedrock_elevation_m = 480.0;
        let mut aq_s = AquiferState::default();
        aq_s.storage_mm = 2900.0; // Water table very close to ground surface -> triggers capillary rise
        aq_s.head_m = 499.3;

        let mut model = DripModel::new(
            cfg,
            vec![hp],
            vec![HruState::default()],
            vec![ap],
            vec![aq_s],
            Vec::new(),
            vec![ReachParams::default()],
            vec![ReachState::default()],
            ReachNetwork::single_reach(1),
        )
        .unwrap();

        let out = model.step(&[Forcing { precip_mm: 0.0, temp_c: 15.0, ..Default::default() }]);
        assert!(model.aquifer_fluxes[0].capillary_rise_mm > 0.0);
        assert!(
            out.mass_balance.balance_error_m3 < 1e-4,
            "Capillary rise violated mass balance with mismatched areas: {}",
            out.mass_balance.balance_error_m3
        );
    }

    #[test]
    fn test_topographic_boussinesq_and_non_last_outlet() {
        // Reach 0 is outlet (None), Reach 1 drains into Reach 0 -> tests topological outlet != .last()
        let net = ReachNetwork::new(vec![None, Some(0)], vec![(0, 1.0), (1, 1.0)]).unwrap();
        let mut cfg = ModelConfig::default();
        cfg.lateral_gw = crate::config::LateralGwOption::TopographicBoussinesq;
        let conns = vec![LateralConnection {
            from_idx: 1,
            to_idx: 0,
            distance_m: 1000.0,
            width_m: 500.0,
            transmissivity_m2_s: 0.0, // Boussinesq derives T(h) from K * b, ignoring fixed transmissivity
        }];
        let mut aq0 = AquiferState::default();
        aq0.storage_mm = 300.0;
        aq0.head_m = 482.0;
        let mut aq1 = AquiferState::default();
        aq1.storage_mm = 900.0;
        aq1.head_m = 486.0;

        let mut model = DripModel::new(
            cfg,
            vec![HruParams::default(), HruParams::default()],
            vec![HruState::default(), HruState::default()],
            vec![AquiferParams::default(), AquiferParams::default()],
            vec![aq0, aq1],
            conns,
            vec![ReachParams::default(), ReachParams::default()],
            vec![ReachState::default(), ReachState::default()],
            net,
        )
        .unwrap();

        let f = Forcing { precip_mm: 20.0, temp_c: 15.0, ..Default::default() };
        let sim = model.run(&[vec![f.clone(), f.clone()], vec![f.clone(), f]]);
        assert!(sim.cumulative_balance_error_m3 < 1e-4);
        assert!(
            (sim.outlet_flow_m3_s[1] - sim.streamflow_m3_s[1][0]).abs() < 1e-12,
            "Outlet flow must match topological outlet reach 0, not reach 1"
        );
    }

    #[cfg(feature = "diff")]
    #[test]
    fn test_diff_kge_loss_handles_nan_observations() {
        let dev = candle_core::Device::Cpu;
        let sim = candle_core::Tensor::new(&[1.0f32, 2.0, 3.0, 4.0, 5.0], &dev).unwrap();
        let obs = candle_core::Tensor::new(&[1.1f32, f32::NAN, 2.9, 4.2, f32::NAN], &dev).unwrap();
        let loss = crate::diff::trainer::differentiable_kge_loss(&sim, &obs).unwrap();
        let val = loss.to_scalar::<f32>().unwrap();
        assert!(val.is_finite() && val >= 0.0, "NaN obs poisoned KGE loss: {val}");
    }

    #[test]
    fn test_parallel_determinism_and_conservation() {
        // Build a 320-cell (20x16) grid with D8 overland cascade, 2D lateral Darcy,
        // and a 64-reach multi-level DAG (> PAR_HRU_THRESHOLD and PAR_REACH_THRESHOLD)
        let ny = 20usize;
        let nx = 16usize;
        let n_hru = ny * nx;
        let n_reach = 64usize;

        let mut cfg = ModelConfig::from_preset(crate::config::ModelPreset::Vic);
        cfg.transform = crate::config::TransformOption::KinematicWave;
        cfg.lateral_gw = crate::config::LateralGwOption::DarcyNetwork;
        cfg.stream_aquifer = crate::config::StreamAquiferOption::RiverbedConductance;

        let (_, hru_tpl, hru_s_tpl, aq_tpl, aq_s_tpl, r_tpl, r_s_tpl) =
            DripModel::preset_defaults(crate::config::ModelPreset::Vic);

        let mut hrus_p = Vec::with_capacity(n_hru);
        let mut hrus_s = Vec::with_capacity(n_hru);
        let mut aqs_p = Vec::with_capacity(n_hru);
        let mut aqs_s = Vec::with_capacity(n_hru);
        let mut ov_down = Vec::with_capacity(n_hru);
        let mut hru_to_reach = Vec::with_capacity(n_hru);
        let mut conns = Vec::new();

        for r in 0..ny {
            for c in 0..nx {
                let idx = r * nx + c;
                let mut hp = hru_tpl.clone();
                hp.area_m2 = 1.0e6;
                hp.elevation_m = 1000.0 + (ny - r) as f64 * 15.0 + c as f64 * 2.0;
                hp.temp_offset_c = -0.05 * (ny - r) as f64;
                hrus_p.push(hp);
                hrus_s.push(hru_s_tpl.clone());

                let mut ap = aq_tpl.clone();
                ap.area_m2 = 1.0e6;
                let mut as_ = aq_s_tpl.clone();
                as_.storage_mm = 300.0 + (idx % 7) as f64 * 25.0;
                as_.head_m = ap.bedrock_elevation_m + (as_.storage_mm * 1e-3) / ap.specific_yield;
                aqs_p.push(ap);
                aqs_s.push(as_);

                // Drain south into next row until bottom row hits channel
                ov_down.push(if r + 1 < ny { Some((r + 1) * nx + c) } else { None });
                hru_to_reach.push((idx % n_reach, 1.0));

                if c + 1 < nx {
                    conns.push(LateralConnection {
                        from_idx: idx,
                        to_idx: idx + 1,
                        distance_m: 1000.0,
                        width_m: 1000.0,
                        transmissivity_m2_s: 0.005,
                    });
                }
                if r + 1 < ny {
                    conns.push(LateralConnection {
                        from_idx: idx,
                        to_idx: idx + nx,
                        distance_m: 1000.0,
                        width_m: 1000.0,
                        transmissivity_m2_s: 0.005,
                    });
                }
            }
        }

        // Binary-like 2-level reach tree: 0..48 drain into 48..63, 48..62 drain into 63 (outlet)
        let mut downstream = vec![None; n_reach];
        for i in 0..48 {
            downstream[i] = Some(48 + (i % 15));
        }
        for i in 48..63 {
            downstream[i] = Some(63);
        }
        let mut reaches_p = Vec::with_capacity(n_reach);
        let mut reaches_s = Vec::with_capacity(n_reach);
        for i in 0..n_reach {
            let mut rp = r_tpl.clone();
            rp.connected_aquifer_idx = Some(i);
            reaches_p.push(rp);
            reaches_s.push(r_s_tpl.clone());
        }

        let net = ReachNetwork::new(downstream, hru_to_reach)
            .unwrap()
            .with_overland_routing(ov_down)
            .unwrap();

        let base = DripModel::new(
            cfg, hrus_p, hrus_s, aqs_p, aqs_s, conns, reaches_p, reaches_s, net,
        )
        .unwrap();

        let forcings: Vec<Vec<Forcing>> = (0..10)
            .map(|t| {
                (0..n_hru)
                    .map(|i| Forcing {
                        precip_mm: if t % 2 == 0 { 15.0 + (i % 5) as f64 } else { 2.0 },
                        temp_c: 8.0 + (t as f64) * 0.5,
                        temp_min_c: 3.0,
                        temp_max_c: 13.0,
                        ..Default::default()
                    })
                    .collect()
            })
            .collect();

        let mut m1 = base.clone();
        let out_1 = m1.run_with_options_threaded(forcings.len(), true, Some(1), |t, buf| {
            buf.clear();
            buf.extend_from_slice(&forcings[t]);
        });

        let mut m4 = base.clone();
        let out_4 = m4.run_with_options_threaded(forcings.len(), true, Some(4), |t, buf| {
            buf.clear();
            buf.extend_from_slice(&forcings[t]);
        });

        let mut m4_fast = base;
        let out_4_fast = m4_fast.run_with_options_threaded(forcings.len(), false, Some(4), |t, buf| {
            buf.clear();
            buf.extend_from_slice(&forcings[t]);
        });

        assert!(out_1.cumulative_balance_error_m3 < 1e-4);
        assert!(out_4.cumulative_balance_error_m3 < 1e-4);
        assert!(out_4_fast.cumulative_balance_error_m3 < 1e-4);

        // Bit-for-bit determinism across 1 vs 4 threads and return_grids=false vs true
        assert_eq!(out_1.outlet_flow_m3_s, out_4.outlet_flow_m3_s);
        assert_eq!(out_1.streamflow_m3_s, out_4.streamflow_m3_s);
        assert_eq!(out_1.mean_swe_mm, out_4.mean_swe_mm);
        assert_eq!(out_1.mean_soil_moisture, out_4.mean_soil_moisture);
        assert_eq!(out_1.hru_et_mm, out_4.hru_et_mm);

        assert_eq!(out_4.outlet_flow_m3_s, out_4_fast.outlet_flow_m3_s);
        assert_eq!(out_4.mean_swe_mm, out_4_fast.mean_swe_mm);
        assert_eq!(out_4.mean_soil_moisture, out_4_fast.mean_soil_moisture);
        assert!(out_4_fast.hru_et_mm.is_empty());
    }
}

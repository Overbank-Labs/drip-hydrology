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

use crate::config::{GroundwaterOption, LateralGwOption, StreamAquiferOption};
use crate::parallel::{should_parallelize, PAR_CONN_THRESHOLD, PAR_HRU_THRESHOLD};
use crate::types::{
    AquiferFluxes, AquiferParams, AquiferState, HruParams, HruState, LateralConnection,
    ReachParams, ReachState,
};

/// Step vertical groundwater storage, recharge, capillary rise, and baseflow.
pub fn step_aquifer_column(
    state: &mut AquiferState,
    params: &AquiferParams,
    recharge_mm: f64,
    soil_state: &mut HruState,
    soil_params: &HruParams,
    option: GroundwaterOption,
    dt_seconds: f64,
) -> AquiferFluxes {
    let mut fluxes = AquiferFluxes {
        recharge_mm,
        ..Default::default()
    };

    let dt_days = dt_seconds / 86400.0;

    match option {
        GroundwaterOption::Passive => {
            // No storage: recharge instantly discharges as baseflow
            fluxes.baseflow_mm = recharge_mm;
            return fluxes;
        }
        GroundwaterOption::LinearReservoir => {
            state.storage_mm += recharge_mm;
            let pot_baseflow = params.baseflow_k * state.storage_mm * dt_days;
            fluxes.baseflow_mm = pot_baseflow.min(state.storage_mm);
            state.storage_mm -= fluxes.baseflow_mm;
            state.head_m = params.bedrock_elevation_m + (state.storage_mm * 1e-3) / params.specific_yield.max(0.01);
        }
        GroundwaterOption::NonlinearPowerLaw => {
            state.storage_mm += recharge_mm;
            let k = params.baseflow_k * 0.05;
            let b = params.baseflow_power.max(1.0);
            let pot_baseflow = (k * state.storage_mm.powf(b)) * dt_days;
            fluxes.baseflow_mm = pot_baseflow.min(state.storage_mm);
            state.storage_mm -= fluxes.baseflow_mm;
            state.head_m = params.bedrock_elevation_m + (state.storage_mm * 1e-3) / params.specific_yield.max(0.01);
        }
        GroundwaterOption::UnconfinedWaterTable => {
            state.storage_mm += recharge_mm;

            // Update water table head
            let sy = params.specific_yield.clamp(0.01, 0.50);
            state.head_m = params.bedrock_elevation_m + (state.storage_mm * 1e-3) / sy;

            // Baseflow drainage driven by head above bedrock
            let saturated_thickness_m = (state.head_m - params.bedrock_elevation_m).max(0.0);
            let k_trans = params.hydraulic_conductivity_m_s * saturated_thickness_m * 86400.0;
            let pot_baseflow_mm = (k_trans * 0.01 * dt_days).min(state.storage_mm);
            fluxes.baseflow_mm = pot_baseflow_mm;
            state.storage_mm -= fluxes.baseflow_mm;

            // Capillary rise into bottom soil layer if water table is within capillary fringe (~1.5m below surface)
            let water_table_depth_m = (params.ground_elevation_m - state.head_m).max(0.0);
            if water_table_depth_m < 1.5 && !soil_state.soil_moisture_fraction.is_empty() {
                let bottom_idx = soil_state.soil_moisture_fraction.len() - 1;
                let phi = soil_params.soil_porosity.get(bottom_idx).copied().unwrap_or(0.40);
                let current_theta = soil_state.soil_moisture_fraction[bottom_idx];
                let thick_m = soil_params.soil_layer_thickness_m.get(bottom_idx).copied().unwrap_or(1.0).max(1e-3);
                let aq_area = params.area_m2.max(1.0);
                let hru_area = soil_params.area_m2.max(1.0);

                let soil_deficit_m3 = (phi - current_theta).max(0.0) * thick_m * hru_area;
                let pot_rise_m3 = (1.5 - water_table_depth_m) * 2.0 * dt_days * 1e-3 * aq_area;
                let avail_aq_m3 = state.storage_mm * 1e-3 * aq_area;
                let act_vol_m3 = pot_rise_m3.min(soil_deficit_m3).min(avail_aq_m3);

                let rise_aq_mm = (act_vol_m3 / aq_area) * 1000.0;
                state.storage_mm -= rise_aq_mm;
                soil_state.soil_moisture_fraction[bottom_idx] += act_vol_m3 / (thick_m * hru_area);
                fluxes.capillary_rise_mm = rise_aq_mm;
            }

            state.head_m = params.bedrock_elevation_m + (state.storage_mm * 1e-3) / sy;
        }
        GroundwaterOption::KarstDualPorosity => {
            // Recharge splits: 70% to slow matrix, 30% to fast conduit
            let matrix_recharge = recharge_mm * 0.70;
            let conduit_recharge = recharge_mm * 0.30;

            state.deep_storage_mm += matrix_recharge;
            state.storage_mm += conduit_recharge;

            // Bidirectional exchange flux between matrix and conduit
            let ex_flux = params.karst_exchange_k * (state.deep_storage_mm - state.storage_mm) * dt_days;
            if ex_flux > 0.0 {
                let transfer = ex_flux.min(state.deep_storage_mm);
                state.deep_storage_mm -= transfer;
                state.storage_mm += transfer;
            } else if ex_flux < 0.0 {
                let transfer = (-ex_flux).min(state.storage_mm);
                state.storage_mm -= transfer;
                state.deep_storage_mm += transfer;
            }

            // Rapid conduit discharge to spring / stream
            let pot_conduit_q = params.karst_conduit_k * state.storage_mm * dt_days;
            fluxes.karst_conduit_flow_mm = pot_conduit_q.min(state.storage_mm);
            state.storage_mm -= fluxes.karst_conduit_flow_mm;

            // Slow matrix baseflow
            let pot_matrix_q = params.baseflow_k * state.deep_storage_mm * dt_days;
            fluxes.baseflow_mm = pot_matrix_q.min(state.deep_storage_mm);
            state.deep_storage_mm -= fluxes.baseflow_mm;

            // Keep hydraulic head synchronized with drainable karst storage
            let sy = params.specific_yield.clamp(0.01, 0.50);
            state.head_m = params.bedrock_elevation_m
                + ((state.storage_mm + state.deep_storage_mm) * 1e-3) / sy;
        }
        GroundwaterOption::WflowSbm => {
            let (bflow, cap_rise, leak) = crate::physics::wflow::step_wflow_groundwater(
                state,
                soil_state,
                params,
                soil_params,
                recharge_mm,
                dt_seconds,
            );
            fluxes.baseflow_mm = bflow;
            fluxes.capillary_rise_mm = cap_rise;
            fluxes.leakage_mm = leak;
        }
    }

    fluxes
}

/// Step 2D lateral Darcy flow across connected aquifer cells.
/// Conserves total groundwater volume strictly.
pub fn step_lateral_darcy(
    aquifer_states: &mut [AquiferState],
    aquifer_params: &[AquiferParams],
    connections: &[LateralConnection],
    option: LateralGwOption,
    dt_seconds: f64,
) {
    if option == LateralGwOption::Isolated || connections.is_empty() {
        return;
    }

    let n = aquifer_states.len();
    let compute_edge = |conn: &LateralConnection| -> f64 {
        let i = conn.from_idx;
        let j = conn.to_idx;
        if i >= n || j >= n || i == j {
            return 0.0;
        }
        let dh = aquifer_states[i].head_m - aquifer_states[j].head_m;
        let grad = dh / conn.distance_m.max(10.0);
        let eff_transmissivity = match option {
            LateralGwOption::TopographicBoussinesq => {
                // Dupuit-Boussinesq unconfined flow: T(h) = K_eff * mean_saturated_thickness
                let b_i = (aquifer_states[i].head_m - aquifer_params[i].bedrock_elevation_m).max(0.0);
                let b_j = (aquifer_states[j].head_m - aquifer_params[j].bedrock_elevation_m).max(0.0);
                let k_eff = 0.5
                    * (aquifer_params[i].hydraulic_conductivity_m_s.max(0.0)
                        + aquifer_params[j].hydraulic_conductivity_m_s.max(0.0));
                k_eff * 0.5 * (b_i + b_j)
            }
            LateralGwOption::DarcyNetwork => conn.transmissivity_m2_s.max(0.0),
            LateralGwOption::Isolated => 0.0,
        };
        eff_transmissivity * grad * conn.width_m * dt_seconds
    };

    let raw_transfers: Vec<f64> = if should_parallelize(connections.len(), PAR_CONN_THRESHOLD) {
        connections.par_iter().map(compute_edge).collect()
    } else {
        connections.iter().map(compute_edge).collect()
    };

    let mut gross_out_m3 = vec![0.0; n];
    for (k, conn) in connections.iter().enumerate() {
        let q_m3 = raw_transfers[k];
        if q_m3 > 0.0 {
            gross_out_m3[conn.from_idx] += q_m3;
        } else if q_m3 < 0.0 {
            gross_out_m3[conn.to_idx] += -q_m3;
        }
    }

    let calc_scale = |c: usize| -> f64 {
        let max_avail = aquifer_states[c].storage_mm * 1e-3 * aquifer_params[c].area_m2.max(1.0) * 0.9;
        if gross_out_m3[c] > max_avail && gross_out_m3[c] > 0.0 {
            max_avail / gross_out_m3[c]
        } else {
            1.0
        }
    };
    let out_scale: Vec<f64> = if should_parallelize(n, PAR_HRU_THRESHOLD) {
        (0..n).into_par_iter().map(calc_scale).collect()
    } else {
        (0..n).map(calc_scale).collect()
    };

    let mut volume_deltas_m3 = vec![0.0; n];
    for (k, conn) in connections.iter().enumerate() {
        let q_m3 = raw_transfers[k];
        if q_m3 == 0.0 {
            continue;
        }
        let donor = if q_m3 > 0.0 { conn.from_idx } else { conn.to_idx };
        let transfer_m3 = q_m3 * out_scale[donor];
        volume_deltas_m3[conn.from_idx] -= transfer_m3;
        volume_deltas_m3[conn.to_idx] += transfer_m3;
    }

    if should_parallelize(n, PAR_HRU_THRESHOLD) {
        aquifer_states
            .par_iter_mut()
            .zip(aquifer_params.par_iter())
            .zip(volume_deltas_m3.par_iter())
            .for_each(|((aq_s, aq_p), &delta_vol)| {
                let sy = aq_p.specific_yield.clamp(0.01, 0.5);
                let delta_mm = (delta_vol / aq_p.area_m2.max(1.0)) * 1000.0;
                aq_s.storage_mm = (aq_s.storage_mm + delta_mm).max(0.0);
                aq_s.head_m = aq_p.bedrock_elevation_m + (aq_s.storage_mm * 1e-3) / sy;
            });
    } else {
        for i in 0..n {
            let sy = aquifer_params[i].specific_yield.clamp(0.01, 0.5);
            let delta_mm = (volume_deltas_m3[i] / aquifer_params[i].area_m2.max(1.0)) * 1000.0;
            aquifer_states[i].storage_mm = (aquifer_states[i].storage_mm + delta_mm).max(0.0);
            aquifer_states[i].head_m = aquifer_params[i].bedrock_elevation_m
                + (aquifer_states[i].storage_mm * 1e-3) / sy;
        }
    }
}

/// Compute stream-aquifer exchange between a reach and its adjacent aquifer unit.
/// Updates aquifer storage and hydraulic head; returns net exchange discharge in m³/s
/// (positive = gaining reach, water enters reach routing; negative = losing reach, water leaves reach).
/// Reach storage accounting is performed cleanly inside `step_reach_routing` via the returned flux.
pub fn step_stream_aquifer_exchange(
    aquifer_state: &mut AquiferState,
    aquifer_params: &AquiferParams,
    reach_state: &ReachState,
    reach_params: &ReachParams,
    reach_inflow_vol_m3: f64,
    option: StreamAquiferOption,
    dt_seconds: f64,
) -> f64 {
    let b = reach_params.bottom_width_m.max(0.1);
    let len = reach_params.length_m.max(1.0);
    let z = reach_params.side_slope.max(0.0);
    let cross_area = (reach_state.storage_m3 / len).max(0.0);
    // Solve trapezoidal area A = y * (b + z * y) for depth y
    let depth_m = if z > 1e-6 {
        ((-b + (b * b + 4.0 * z * cross_area).sqrt()) / (2.0 * z)).min(10.0)
    } else {
        (cross_area / b).min(10.0)
    };
    let river_stage_m = reach_params.bed_elevation_m + depth_m;
    let head_diff = aquifer_state.head_m - river_stage_m;
    let cond = reach_params.bed_conductance_m2_s.max(0.0);
    let pot_vol_m3 = cond * head_diff * dt_seconds;
    let aq_area = aquifer_params.area_m2.max(1.0);
    let sy = aquifer_params.specific_yield.clamp(0.01, 0.50);

    match option {
        StreamAquiferOption::OneWayGaining => {
            if pot_vol_m3 > 0.0 {
                let avail_gw_m3 = aquifer_state.storage_mm * 1e-3 * aq_area;
                let actual_vol_m3 = pot_vol_m3.min(avail_gw_m3);
                let delta_mm = (actual_vol_m3 / aq_area) * 1000.0;
                aquifer_state.storage_mm -= delta_mm;
                aquifer_state.head_m -= (delta_mm * 1e-3) / sy;
                actual_vol_m3 / dt_seconds
            } else {
                0.0
            }
        }
        StreamAquiferOption::RiverbedConductance => {
            if pot_vol_m3 > 0.0 {
                // Aquifer discharges into stream (gaining)
                let avail_gw_m3 = aquifer_state.storage_mm * 1e-3 * aq_area;
                let actual_vol_m3 = pot_vol_m3.min(avail_gw_m3);
                let delta_mm = (actual_vol_m3 / aq_area) * 1000.0;
                aquifer_state.storage_mm -= delta_mm;
                aquifer_state.head_m -= (delta_mm * 1e-3) / sy;
                actual_vol_m3 / dt_seconds
            } else if pot_vol_m3 < 0.0 {
                // Stream loses water into aquifer (losing), capped by available reach + inflow volume
                let avail_stream_m3 = (reach_state.storage_m3 + reach_inflow_vol_m3).max(0.0);
                let actual_vol_m3 = (-pot_vol_m3).min(avail_stream_m3);
                let delta_mm = (actual_vol_m3 / aq_area) * 1000.0;
                aquifer_state.storage_mm += delta_mm;
                aquifer_state.head_m += (delta_mm * 1e-3) / sy;
                -actual_vol_m3 / dt_seconds
            } else {
                0.0
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_aquifer_column_conservation() {
        let params = AquiferParams::default();
        let soil_params = HruParams::default();
        let recharge = 20.0;

        for opt in [
            GroundwaterOption::LinearReservoir,
            GroundwaterOption::NonlinearPowerLaw,
            GroundwaterOption::UnconfinedWaterTable,
            GroundwaterOption::KarstDualPorosity,
            GroundwaterOption::WflowSbm,
        ] {
            let mut state = AquiferState::default();
            let mut soil_state = HruState::default();
            let initial_gw = state.storage_mm + state.deep_storage_mm;

            let fluxes = step_aquifer_column(
                &mut state,
                &params,
                recharge,
                &mut soil_state,
                &soil_params,
                opt,
                86400.0,
            );

            let final_gw = state.storage_mm + state.deep_storage_mm;
            let drained = fluxes.baseflow_mm + fluxes.karst_conduit_flow_mm + fluxes.capillary_rise_mm + fluxes.leakage_mm;
            let diff = (initial_gw + recharge) - (final_gw + drained);
            assert!(
                diff.abs() < 1e-10,
                "Aquifer mass conservation failed for {opt:?}: diff={diff}"
            );
        }
    }

    #[test]
    fn test_lateral_darcy_volume_conservation() {
        let mut states = vec![
            AquiferState {
                head_m: 500.0,
                storage_mm: 800.0,
                ..Default::default()
            },
            AquiferState {
                head_m: 480.0,
                storage_mm: 400.0,
                ..Default::default()
            },
        ];
        let params = vec![AquiferParams::default(), AquiferParams::default()];
        let conns = vec![LateralConnection {
            from_idx: 0,
            to_idx: 1,
            distance_m: 1000.0,
            width_m: 500.0,
            transmissivity_m2_s: 0.05,
        }];

        let initial_sum = states[0].storage_mm + states[1].storage_mm;
        step_lateral_darcy(&mut states, &params, &conns, LateralGwOption::DarcyNetwork, 3600.0);
        let final_sum = states[0].storage_mm + states[1].storage_mm;

        assert!((initial_sum - final_sum).abs() < 1e-10);
    }

    #[test]
    fn test_lateral_darcy_multi_edge_star_conservation() {
        let mut states = vec![
            AquiferState { head_m: 600.0, storage_mm: 5.0, ..Default::default() },
            AquiferState { head_m: 450.0, storage_mm: 100.0, ..Default::default() },
            AquiferState { head_m: 450.0, storage_mm: 100.0, ..Default::default() },
            AquiferState { head_m: 450.0, storage_mm: 100.0, ..Default::default() },
            AquiferState { head_m: 450.0, storage_mm: 100.0, ..Default::default() },
        ];
        let params = vec![AquiferParams::default(); 5];
        let conns: Vec<LateralConnection> = (1..5)
            .map(|j| LateralConnection {
                from_idx: 0,
                to_idx: j,
                distance_m: 100.0,
                width_m: 1000.0,
                transmissivity_m2_s: 1.0,
            })
            .collect();

        let init_sum: f64 = states.iter().map(|s| s.storage_mm).sum();
        step_lateral_darcy(&mut states, &params, &conns, LateralGwOption::DarcyNetwork, 86400.0);
        let final_sum: f64 = states.iter().map(|s| s.storage_mm).sum();
        assert!((init_sum - final_sum).abs() < 1e-10, "Star Darcy created/lost mass: {} vs {}", init_sum, final_sum);
        assert!(states[0].storage_mm >= 0.0);
    }
}

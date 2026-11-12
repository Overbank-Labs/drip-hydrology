use crate::config::{GroundwaterOption, LateralGwOption, StreamAquiferOption};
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
                let thick_mm = soil_params.soil_layer_thickness_m.get(bottom_idx).copied().unwrap_or(1.0) * 1000.0;

                let deficit_mm = (phi - current_theta).max(0.0) * thick_mm;
                let max_rise_mm = (1.5 - water_table_depth_m) * 2.0 * dt_days;
                let rise_mm = max_rise_mm.min(deficit_mm).min(state.storage_mm);

                state.storage_mm -= rise_mm;
                soil_state.soil_moisture_fraction[bottom_idx] += rise_mm / thick_mm;
                fluxes.capillary_rise_mm = rise_mm;
            }

            state.head_m = params.bedrock_elevation_m + (state.storage_mm * 1e-3) / sy;
        }
        GroundwaterOption::KarstDualPorosity => {
            // Recharge splits: 70% to slow matrix, 30% to fast conduit
            let matrix_recharge = recharge_mm * 0.70;
            let conduit_recharge = recharge_mm * 0.30;

            state.deep_storage_mm += matrix_recharge;
            state.storage_mm += conduit_recharge;

            // Exchange flux between matrix and conduit
            let ex_flux = params.karst_exchange_k * (state.deep_storage_mm - state.storage_mm) * dt_days;
            if ex_flux > 0.0 {
                let transfer = ex_flux.min(state.deep_storage_mm);
                state.deep_storage_mm -= transfer;
                state.storage_mm += transfer;
            }

            // Rapid conduit discharge to spring / stream
            let pot_conduit_q = params.karst_conduit_k * state.storage_mm * dt_days;
            fluxes.karst_conduit_flow_mm = pot_conduit_q.min(state.storage_mm);
            state.storage_mm -= fluxes.karst_conduit_flow_mm;

            // Slow matrix baseflow
            let pot_matrix_q = params.baseflow_k * state.deep_storage_mm * dt_days;
            fluxes.baseflow_mm = pot_matrix_q.min(state.deep_storage_mm);
            state.deep_storage_mm -= fluxes.baseflow_mm;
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
    let mut raw_transfers = vec![0.0; connections.len()];
    let mut gross_out_m3 = vec![0.0; n];

    for (k, conn) in connections.iter().enumerate() {
        let i = conn.from_idx;
        let j = conn.to_idx;
        if i >= n || j >= n || i == j {
            continue;
        }

        let dh = aquifer_states[i].head_m - aquifer_states[j].head_m;
        let grad = dh / conn.distance_m.max(10.0);
        let q_m3 = conn.transmissivity_m2_s * grad * conn.width_m * dt_seconds;
        raw_transfers[k] = q_m3;
        if q_m3 > 0.0 {
            gross_out_m3[i] += q_m3;
        } else if q_m3 < 0.0 {
            gross_out_m3[j] += -q_m3;
        }
    }

    let out_scale: Vec<f64> = (0..n)
        .map(|c| {
            let max_avail = aquifer_states[c].storage_mm * 1e-3 * aquifer_params[c].area_m2.max(1.0) * 0.9;
            if gross_out_m3[c] > max_avail && gross_out_m3[c] > 0.0 {
                max_avail / gross_out_m3[c]
            } else {
                1.0
            }
        })
        .collect();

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

    for i in 0..n {
        let sy = aquifer_params[i].specific_yield.clamp(0.01, 0.5);
        let delta_mm = (volume_deltas_m3[i] / aquifer_params[i].area_m2.max(1.0)) * 1000.0;
        aquifer_states[i].storage_mm = (aquifer_states[i].storage_mm + delta_mm).max(0.0);
        aquifer_states[i].head_m = aquifer_params[i].bedrock_elevation_m
            + (aquifer_states[i].storage_mm * 1e-3) / sy;
    }
}

/// Compute bi-directional stream-aquifer exchange between a reach and its adjacent aquifer unit.
/// Directly transfers volume between reach storage and aquifer storage.
/// Returns net exchange discharge in m³/s (positive = gaining reach, water entered stream; negative = losing reach).
pub fn step_stream_aquifer_exchange(
    aquifer_state: &mut AquiferState,
    aquifer_params: &AquiferParams,
    reach_state: &mut ReachState,
    reach_params: &ReachParams,
    option: StreamAquiferOption,
    dt_seconds: f64,
) -> f64 {
    match option {
        StreamAquiferOption::OneWayGaining => 0.0,
        StreamAquiferOption::RiverbedConductance => {
            let river_stage_m = reach_params.bed_elevation_m
                + (reach_state.storage_m3 / (reach_params.bottom_width_m * reach_params.length_m.max(1.0))).min(10.0);
            let head_diff = aquifer_state.head_m - river_stage_m;
            let cond = reach_params.bed_conductance_m2_s.max(0.0);

            // Exchange discharge Q = C * (h_gw - h_riv)
            let q_exchange_m3_s = cond * head_diff;
            let pot_vol_m3 = q_exchange_m3_s * dt_seconds;
            let aq_area = aquifer_params.area_m2.max(1.0);

            if pot_vol_m3 > 0.0 {
                // Aquifer discharges into stream (gaining)
                let avail_gw_m3 = aquifer_state.storage_mm * 1e-3 * aq_area;
                let actual_vol_m3 = pot_vol_m3.min(avail_gw_m3);
                aquifer_state.storage_mm -= (actual_vol_m3 / aq_area) * 1000.0;
                reach_state.storage_m3 += actual_vol_m3;
                actual_vol_m3 / dt_seconds
            } else {
                // Stream loses water into aquifer (losing)
                let avail_stream_m3 = reach_state.storage_m3;
                let actual_vol_m3 = (-pot_vol_m3).min(avail_stream_m3);
                reach_state.storage_m3 -= actual_vol_m3;
                aquifer_state.storage_mm += (actual_vol_m3 / aq_area) * 1000.0;
                -actual_vol_m3 / dt_seconds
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

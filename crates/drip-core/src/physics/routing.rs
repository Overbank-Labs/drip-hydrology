use crate::config::RoutingOption;
use crate::types::{ReachFluxes, ReachParams, ReachState};

/// Step channel reach routing over a single timestep.
/// Conserves water mass: initial_storage + (inflow - outflow) * dt == new_storage.
pub fn step_reach_routing(
    reach_state: &mut ReachState,
    reach_params: &ReachParams,
    upstream_inflow_m3_s: f64,
    lateral_inflow_m3_s: f64,
    stream_aquifer_exchange_m3_s: f64,
    option: RoutingOption,
    dt_seconds: f64,
) -> ReachFluxes {
    let total_inflow_m3_s = (upstream_inflow_m3_s + lateral_inflow_m3_s).max(0.0);

    // Record inflow history for convolution / lag methods
    reach_state.inflow_history_m3_s.insert(0, total_inflow_m3_s);
    if reach_state.inflow_history_m3_s.len() > 50 {
        reach_state.inflow_history_m3_s.pop();
    }

    let outflow_m3_s = match option {
        RoutingOption::ImpulseResponse => {
            let weights = &reach_params.unit_hydrograph_weights;
            if weights.is_empty() {
                total_inflow_m3_s
            } else {
                let mut routed = 0.0;
                let mut sum_w = 0.0;
                for (k, &w) in weights.iter().enumerate() {
                    let inf = reach_state.inflow_history_m3_s.get(k).copied().unwrap_or(total_inflow_m3_s);
                    routed += w * inf;
                    sum_w += w;
                }
                if sum_w > 0.0 {
                    routed / sum_w
                } else {
                    total_inflow_m3_s
                }
            }
        }
        RoutingOption::LumpedLag => {
            let lag = reach_params.lag_steps;
            reach_state
                .inflow_history_m3_s
                .get(lag)
                .copied()
                .unwrap_or(total_inflow_m3_s)
        }
        RoutingOption::MuskingumCunge => {
            // Muskingum-Cunge variable parameter routing
            let dx = reach_params.length_m.max(100.0);
            let s0 = reach_params.slope.max(1e-5);
            let n = reach_params.manning_n.clamp(0.015, 0.15);
            let b = reach_params.bottom_width_m.max(1.0);

            // Estimate normal depth and celerity from reference inflow
            let q_ref = total_inflow_m3_s.max(0.1);
            let y_approx = ((q_ref * n) / (b * s0.sqrt())).powf(0.6).max(0.05);
            let v_approx = q_ref / (b * y_approx);
            let celerity = (5.0 / 3.0) * v_approx.max(0.1);

            let k_sec = dx / celerity;
            let x_param = (0.5 * (1.0 - q_ref / (b * s0 * celerity * dx))).clamp(0.0, 0.49);

            let denom = 2.0 * k_sec * (1.0 - x_param) + dt_seconds;
            let c1 = (dt_seconds - 2.0 * k_sec * x_param) / denom;
            let c2 = (dt_seconds + 2.0 * k_sec * x_param) / denom;
            let c3 = (2.0 * k_sec * (1.0 - x_param) - dt_seconds) / denom;

            let prev_inflow = reach_state.inflow_history_m3_s.get(1).copied().unwrap_or(total_inflow_m3_s);
            let prev_outflow = reach_state.outflow_m3_s;

            let q_out = c1 * total_inflow_m3_s + c2 * prev_inflow + c3 * prev_outflow;
            q_out.max(0.0)
        }
        RoutingOption::KinematicWave => {
            // Nonlinear storage routing approximation of kinematic wave: S = K * Q^m
            let s0 = reach_params.slope.max(1e-5);
            let n = reach_params.manning_n.clamp(0.015, 0.15);
            let b = reach_params.bottom_width_m.max(1.0);
            let dx = reach_params.length_m.max(100.0);

            // Rating relationship: Q = alpha * S^beta
            // Q = (1/n) * S0^(1/2) * (S / (b * dx))^(5/3) * b
            let alpha = (1.0 / n) * s0.sqrt() * b.powf(-2.0 / 3.0) * dx.powf(-5.0 / 3.0);
            let beta = 5.0 / 3.0;

            let current_storage = reach_state.storage_m3 + total_inflow_m3_s * dt_seconds;
            if current_storage <= 0.0 {
                0.0
            } else {
                let q_est = alpha * current_storage.powf(beta);
                // Cannot release more than available storage in timestep
                let max_q = current_storage / dt_seconds;
                q_est.clamp(0.0, max_q)
            }
        }
        RoutingOption::Muskingum => {
            let k_sec = (reach_params.muskingum_k_hours * 3600.0).max(dt_seconds * 0.1);
            let x = reach_params.muskingum_x.clamp(0.0, 0.5);

            let denom = 2.0 * k_sec * (1.0 - x) + dt_seconds;
            let c1 = (dt_seconds - 2.0 * k_sec * x) / denom;
            let c2 = (dt_seconds + 2.0 * k_sec * x) / denom;
            let c3 = (2.0 * k_sec * (1.0 - x) - dt_seconds) / denom;

            let prev_inflow = reach_state.inflow_history_m3_s.get(1).copied().unwrap_or(total_inflow_m3_s);
            let prev_outflow = reach_state.outflow_m3_s;

            let q_out = c1 * total_inflow_m3_s + c2 * prev_inflow + c3 * prev_outflow;
            q_out.max(0.0)
        }
        RoutingOption::LevelPoolReservoir => {
            let total_inflow_vol = total_inflow_m3_s * dt_seconds;
            let current_storage = reach_state.storage_m3 + total_inflow_vol;

            if current_storage <= 0.0 {
                0.0
            } else if !reach_params.reservoir_storage_table_m3.is_empty()
                && reach_params.reservoir_storage_table_m3.len() == reach_params.reservoir_outflow_table_m3_s.len()
            {
                // Modified Puls linear interpolation from table
                let s_tab = &reach_params.reservoir_storage_table_m3;
                let q_tab = &reach_params.reservoir_outflow_table_m3_s;
                let n = s_tab.len();

                if current_storage <= s_tab[0] {
                    q_tab[0]
                } else if current_storage >= s_tab[n - 1] {
                    q_tab[n - 1]
                } else {
                    let mut q_interp = 0.0;
                    for i in 0..(n - 1) {
                        if current_storage >= s_tab[i] && current_storage <= s_tab[i + 1] {
                            let frac = (current_storage - s_tab[i]) / (s_tab[i + 1] - s_tab[i] + 1e-12);
                            q_interp = q_tab[i] + frac * (q_tab[i + 1] - q_tab[i]);
                            break;
                        }
                    }
                    q_interp.clamp(0.0, current_storage / dt_seconds)
                }
            } else {
                // Analytical weir + orifice hydraulics
                let area = reach_params.reservoir_area_m2.max(100.0);
                let head = reach_params.bed_elevation_m + (current_storage / area);

                let weir_q = if head > reach_params.weir_crest_elev_m {
                    let h_weir = head - reach_params.weir_crest_elev_m;
                    reach_params.weir_coeff.max(0.0) * reach_params.weir_length_m.max(0.0) * h_weir.powf(1.5)
                } else {
                    0.0
                };

                let orifice_q = if head > reach_params.orifice_center_elev_m {
                    let h_orifice = head - reach_params.orifice_center_elev_m;
                    reach_params.orifice_coeff.max(0.0)
                        * reach_params.orifice_area_m2.max(0.0)
                        * (2.0 * 9.80665 * h_orifice).sqrt()
                } else {
                    0.0
                };

                let total_q = weir_q + orifice_q;
                total_q.clamp(0.0, current_storage / dt_seconds)
            }
        }
    };

    // Update reach storage by continuity: dS = (Inflow - Outflow) * dt
    let total_inflow_vol_m3 = total_inflow_m3_s * dt_seconds;
    let max_possible_outflow_vol_m3 = reach_state.storage_m3 + total_inflow_vol_m3;
    let actual_outflow_vol_m3 = (outflow_m3_s * dt_seconds).clamp(0.0, max_possible_outflow_vol_m3);
    let actual_outflow_m3_s = actual_outflow_vol_m3 / dt_seconds;

    reach_state.storage_m3 = (reach_state.storage_m3 + total_inflow_vol_m3 - actual_outflow_vol_m3).max(0.0);
    reach_state.outflow_m3_s = actual_outflow_m3_s;

    // Optional diversion split
    let (net_outflow_m3_s, diverted_m3_s) = if reach_params.diversion_fraction > 0.0
        && actual_outflow_m3_s > reach_params.diversion_threshold_m3_s
    {
        let excess = actual_outflow_m3_s - reach_params.diversion_threshold_m3_s;
        let mut div = excess * reach_params.diversion_fraction.clamp(0.0, 1.0);
        if reach_params.diversion_max_m3_s > 0.0 {
            div = div.min(reach_params.diversion_max_m3_s);
        }
        let div = div.clamp(0.0, actual_outflow_m3_s);
        (actual_outflow_m3_s - div, div)
    } else {
        (actual_outflow_m3_s, 0.0)
    };

    ReachFluxes {
        upstream_inflow_m3_s,
        lateral_inflow_m3_s,
        stream_aquifer_exchange_m3_s,
        outflow_m3_s: net_outflow_m3_s,
        diverted_outflow_m3_s: diverted_m3_s,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_routing_mass_conservation() {
        let params = ReachParams::default();

        for opt in [
            RoutingOption::ImpulseResponse,
            RoutingOption::LumpedLag,
            RoutingOption::MuskingumCunge,
            RoutingOption::KinematicWave,
            RoutingOption::Muskingum,
            RoutingOption::LevelPoolReservoir,
        ] {
            let mut state = ReachState {
                storage_m3: 50_000.0,
                outflow_m3_s: 5.0,
                inflow_history_m3_s: vec![5.0; 10],
            };
            let initial_storage = state.storage_m3;
            let upstream_in = 10.0;
            let lateral_in = 2.0;
            let dt = 3600.0;

            let fluxes = step_reach_routing(&mut state, &params, upstream_in, lateral_in, 0.0, opt, dt);

            let final_storage = state.storage_m3;
            let total_in_vol = (upstream_in + lateral_in) * dt;
            let out_vol = (fluxes.outflow_m3_s + fluxes.diverted_outflow_m3_s) * dt;

            let diff = (initial_storage + total_in_vol) - (final_storage + out_vol);
            assert!(
                diff.abs() < 1e-8,
                "Routing conservation failed for {opt:?}: diff={diff}"
            );
        }
    }
}

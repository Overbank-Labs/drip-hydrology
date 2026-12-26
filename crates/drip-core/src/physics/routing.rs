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

use crate::config::RoutingOption;
use crate::types::{ReachFluxes, ReachParams, ReachState};

/// Evaluate level-pool reservoir outflow Q(S) in m³/s for a given storage S in m³.
fn reservoir_outflow_at_storage(storage_m3: f64, reach_params: &ReachParams) -> f64 {
    if storage_m3 <= 0.0 {
        return 0.0;
    }
    if !reach_params.reservoir_storage_table_m3.is_empty()
        && reach_params.reservoir_storage_table_m3.len()
            == reach_params.reservoir_outflow_table_m3_s.len()
    {
        let s_tab = &reach_params.reservoir_storage_table_m3;
        let q_tab = &reach_params.reservoir_outflow_table_m3_s;
        let n = s_tab.len();
        if storage_m3 <= s_tab[0] {
            return q_tab[0].max(0.0);
        }
        if storage_m3 >= s_tab[n - 1] {
            return q_tab[n - 1].max(0.0);
        }
        for i in 0..(n - 1) {
            if storage_m3 >= s_tab[i] && storage_m3 <= s_tab[i + 1] {
                let frac = (storage_m3 - s_tab[i]) / (s_tab[i + 1] - s_tab[i] + 1e-12);
                return (q_tab[i] + frac * (q_tab[i + 1] - q_tab[i])).max(0.0);
            }
        }
        return q_tab[n - 1].max(0.0);
    }

    let area = reach_params.reservoir_area_m2.max(100.0);
    let head = reach_params.bed_elevation_m + (storage_m3 / area);

    let weir_q = if head > reach_params.weir_crest_elev_m {
        let h_weir = head - reach_params.weir_crest_elev_m;
        reach_params.weir_coeff.max(0.0)
            * reach_params.weir_length_m.max(0.0)
            * h_weir.powf(1.5)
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

    (weir_q + orifice_q).max(0.0)
}

/// Step channel reach routing over a single timestep (passive defaults).
pub fn step_reach_routing(
    reach_state: &mut ReachState,
    reach_params: &ReachParams,
    upstream_inflow_m3_s: f64,
    lateral_inflow_m3_s: f64,
    stream_aquifer_exchange_m3_s: f64,
    option: RoutingOption,
    dt_seconds: f64,
) -> ReachFluxes {
    step_reach_routing_controlled(
        reach_state,
        reach_params,
        upstream_inflow_m3_s,
        lateral_inflow_m3_s,
        stream_aquifer_exchange_m3_s,
        option,
        dt_seconds,
        0,
        0.0,
        None,
        0.0,
    )
}

/// Step channel reach or managed rule-curve reservoir routing over a single timestep.
/// Supports seasonal target-storage guide curves, minimum environmental flows, maximum gated
/// releases, prescribed releases, direct reservoir atmospheric exchange (`direct_atm_vol_m3`),
/// and time-varying scheduled diversions while strictly conserving water mass.
#[allow(clippy::too_many_arguments)]
pub fn step_reach_routing_controlled(
    reach_state: &mut ReachState,
    reach_params: &ReachParams,
    upstream_inflow_m3_s: f64,
    lateral_inflow_m3_s: f64,
    stream_aquifer_exchange_m3_s: f64,
    option: RoutingOption,
    dt_seconds: f64,
    month_idx: usize,
    scheduled_diversion_m3_s: f64,
    prescribed_release_m3_s: Option<f64>,
    direct_atm_vol_m3: f64,
) -> ReachFluxes {
    // Include stream-aquifer exchange and optional direct reservoir atmospheric flux
    let direct_atm_m3_s = direct_atm_vol_m3 / dt_seconds;
    let net_inflow_m3_s =
        upstream_inflow_m3_s + lateral_inflow_m3_s + stream_aquifer_exchange_m3_s + direct_atm_m3_s;
    let total_inflow_m3_s = net_inflow_m3_s.max(0.0);

    // Record inflow history with capacity sufficient for configured lag_steps / UH weights
    let max_history = (reach_params.lag_steps + 2)
        .max(reach_params.unit_hydrograph_weights.len() + 2)
        .max(50)
        .min(2048);
    reach_state.inflow_history_m3_s.insert(0, total_inflow_m3_s);
    if reach_state.inflow_history_m3_s.len() > max_history {
        reach_state.inflow_history_m3_s.truncate(max_history);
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
            // Muskingum-Cunge variable parameter routing with trapezoidal channel geometry
            let dx = reach_params.length_m.max(100.0);
            let s0 = reach_params.slope.max(1e-5);
            let n = reach_params.manning_n.clamp(0.015, 0.20);
            let b = reach_params.bottom_width_m.max(0.5);
            let z = reach_params.side_slope.max(0.0);

            let q_ref = total_inflow_m3_s.max(0.1);
            // Solve normal depth y via 4 fixed-point/Newton iterations for trapezoidal Manning
            let mut y = ((q_ref * n) / (b * s0.sqrt())).powf(0.6).max(0.05);
            if z > 1e-6 {
                for _ in 0..4 {
                    let area = y * (b + z * y);
                    let perim = b + 2.0 * y * (1.0 + z * z).sqrt();
                    let r_h = (area / perim).max(1e-4);
                    let q_calc = (1.0 / n) * area * r_h.powf(2.0 / 3.0) * s0.sqrt();
                    let top_w = b + 2.0 * z * y;
                    let dq_dy = (q_calc / area.max(1e-6)) * (5.0 / 3.0) * top_w;
                    if dq_dy > 1e-9 {
                        y = (y - (q_calc - q_ref) / dq_dy).max(0.02);
                    }
                }
            }
            let area = y * (b + z * y);
            let top_width = b + 2.0 * z * y;
            let v_approx = q_ref / area.max(1e-4);
            let celerity = (5.0 / 3.0) * v_approx.max(0.1);

            let k_sec = dx / celerity;
            let x_param = (0.5 * (1.0 - q_ref / (top_width * s0 * celerity * dx))).clamp(0.0, 0.49);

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
            // Trapezoidal Manning kinematic wave storage-discharge relationship
            let s0 = reach_params.slope.max(1e-5);
            let n = reach_params.manning_n.clamp(0.015, 0.20);
            let b = reach_params.bottom_width_m.max(0.5);
            let z = reach_params.side_slope.max(0.0);
            let dx = reach_params.length_m.max(100.0);

            let current_storage = (reach_state.storage_m3 + net_inflow_m3_s * dt_seconds).max(0.0);
            if current_storage <= 0.0 {
                0.0
            } else {
                let area = current_storage / dx;
                let depth = if z > 1e-6 {
                    (-b + (b * b + 4.0 * z * area).sqrt()) / (2.0 * z)
                } else {
                    area / b
                };
                let perim = b + 2.0 * depth * (1.0 + z * z).sqrt();
                let r_h = (area / perim.max(1e-6)).max(0.0);
                let q_est = (1.0 / n) * area * r_h.powf(2.0 / 3.0) * s0.sqrt();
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
            // Unconditionally stable implicit backward-Euler level-pool solver with optional
            // prescribed release, seasonal target-storage guide curve, and environmental min flow.
            let s_avail = (reach_state.storage_m3 + net_inflow_m3_s * dt_seconds).max(0.0);
            if s_avail <= 0.0 {
                0.0
            } else {
                let max_phys_q = s_avail / dt_seconds;
                // 1. Prescribed release time series overrides rule/passive curve when finite & >= 0
                if let Some(q_prescribed) = prescribed_release_m3_s {
                    if q_prescribed.is_finite() && q_prescribed >= 0.0 {
                        q_prescribed.min(max_phys_q)
                    } else {
                        0.0
                    }
                } else {
                    // 2. Passive spillway / orifice / Modified-Puls outflow via monotone bisection
                    let mut lo = 0.0;
                    let mut hi = s_avail;
                    for _ in 0..32 {
                        let mid = 0.5 * (lo + hi);
                        let lhs = mid + reservoir_outflow_at_storage(mid, reach_params) * dt_seconds;
                        if lhs < s_avail {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    let s_new = 0.5 * (lo + hi);
                    let q_passive = ((s_avail - s_new) / dt_seconds).clamp(0.0, max_phys_q);

                    // 3. Seasonal target-storage guide curve (12 months) if configured
                    let q_managed = if reach_params.reservoir_target_storage_m3.len() == 12 {
                        let target_s =
                            reach_params.reservoir_target_storage_m3[month_idx.min(11)].max(0.0);
                        let min_q = reach_params.reservoir_min_release_m3_s.max(0.0);
                        let max_q = reach_params.reservoir_max_release_m3_s.max(0.0);
                        let mut q_guide = if s_avail > target_s {
                            let excess_q = (s_avail - target_s) / dt_seconds;
                            if max_q > 0.0 {
                                excess_q.min(max_q)
                            } else {
                                excess_q
                            }
                        } else {
                            0.0
                        };
                        q_guide = q_guide.max(min_q);
                        // Emergency spillway safety: never hold back uncontrolled spillway discharge
                        q_guide.max(q_passive)
                    } else if reach_params.reservoir_min_release_m3_s > 0.0 {
                        let mut q = q_passive.max(reach_params.reservoir_min_release_m3_s);
                        if reach_params.reservoir_max_release_m3_s > 0.0 {
                            q = q.min(reach_params.reservoir_max_release_m3_s).max(q_passive);
                        }
                        q
                    } else {
                        q_passive
                    };
                    q_managed.clamp(0.0, max_phys_q)
                }
            }
        }
    };

    // Update reach storage by continuity: dS = (NetInflow - Outflow) * dt
    let net_inflow_vol_m3 = net_inflow_m3_s * dt_seconds;
    let max_possible_outflow_vol_m3 = (reach_state.storage_m3 + net_inflow_vol_m3).max(0.0);
    let actual_outflow_vol_m3 = (outflow_m3_s * dt_seconds).clamp(0.0, max_possible_outflow_vol_m3);
    let actual_outflow_m3_s = actual_outflow_vol_m3 / dt_seconds;

    reach_state.storage_m3 = (reach_state.storage_m3 + net_inflow_vol_m3 - actual_outflow_vol_m3).max(0.0);
    reach_state.outflow_m3_s = actual_outflow_m3_s;

    // Optional threshold + scheduled diversion split
    let threshold_div = if reach_params.diversion_fraction > 0.0
        && actual_outflow_m3_s > reach_params.diversion_threshold_m3_s
    {
        let excess = actual_outflow_m3_s - reach_params.diversion_threshold_m3_s;
        let mut div = excess * reach_params.diversion_fraction.clamp(0.0, 1.0);
        if reach_params.diversion_max_m3_s > 0.0 {
            div = div.min(reach_params.diversion_max_m3_s);
        }
        div.max(0.0)
    } else {
        0.0
    };
    let total_div = (threshold_div + scheduled_diversion_m3_s.max(0.0)).clamp(0.0, actual_outflow_m3_s);
    let net_outflow_m3_s = actual_outflow_m3_s - total_div;
    let diverted_m3_s = total_div;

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

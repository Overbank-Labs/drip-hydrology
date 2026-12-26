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

use crate::config::TransformOption;
use crate::types::{HruParams, HruState};

const SCS_T_NORM: [f64; 33] = [
    0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5,
    1.6, 1.7, 1.8, 1.9, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0, 4.5, 5.0,
];
const SCS_Q_NORM: [f64; 33] = [
    0.0, 0.03, 0.10, 0.19, 0.31, 0.47, 0.66, 0.82, 0.93, 0.99, 1.00, 0.99, 0.93, 0.86,
    0.78, 0.68, 0.56, 0.46, 0.39, 0.33, 0.28, 0.207, 0.147, 0.107, 0.077, 0.055, 0.040,
    0.029, 0.021, 0.015, 0.011, 0.005, 0.0,
];

/// Interpolate standard NRCS/HEC-HMS dimensionless unit hydrograph ordinate.
fn interp_scs_ratio(t_ratio: f64) -> f64 {
    if t_ratio <= 0.0 || t_ratio >= 5.0 {
        return 0.0;
    }
    for i in 0..(SCS_T_NORM.len() - 1) {
        if t_ratio >= SCS_T_NORM[i] && t_ratio <= SCS_T_NORM[i + 1] {
            let frac = (t_ratio - SCS_T_NORM[i]) / (SCS_T_NORM[i + 1] - SCS_T_NORM[i]);
            return SCS_Q_NORM[i] + frac * (SCS_Q_NORM[i + 1] - SCS_Q_NORM[i]);
        }
    }
    0.0
}

/// Compute overland direct runoff transformation from surface runoff excess.
/// Conserves mass strictly: input surface runoff either exits at this timestep
/// or is stored in state.runoff_queue_mm / state.overland_storage_mm.
pub fn step_transform(
    surface_runoff_mm: f64,
    state: &mut HruState,
    params: &HruParams,
    option: TransformOption,
    dt_seconds: f64,
) -> f64 {
    if surface_runoff_mm <= 0.0 && state.runoff_queue_mm.is_empty() && state.overland_storage_mm <= 0.0 {
        return 0.0;
    }

    match option {
        TransformOption::Passthrough => surface_runoff_mm,
        TransformOption::ScsUnitHydrograph => {
            let lag_sec = (params.uh_lag_hours * 3600.0).max(dt_seconds * 0.5);
            let tp_sec = 0.5 * dt_seconds + lag_sec;
            let n_steps = ((5.0 * tp_sec) / dt_seconds).ceil() as usize;
            let n_steps = n_steps.clamp(1, 100);

            let mut raw_weights = Vec::with_capacity(n_steps);
            let mut sum_w = 0.0;

            for k in 0..n_steps {
                let t = (k as f64 + 0.5) * dt_seconds;
                let t_norm = (t / tp_sec).max(0.0);
                let w = interp_scs_ratio(t_norm);
                raw_weights.push(w);
                sum_w += w;
            }

            if sum_w <= 0.0 {
                return surface_runoff_mm;
            }

            for (k, &w) in raw_weights.iter().enumerate() {
                let frac = w / sum_w;
                let add_mm = frac * surface_runoff_mm;
                if k >= state.runoff_queue_mm.len() {
                    state.runoff_queue_mm.push(add_mm);
                } else {
                    state.runoff_queue_mm[k] += add_mm;
                }
            }

            if !state.runoff_queue_mm.is_empty() {
                state.runoff_queue_mm.remove(0)
            } else {
                0.0
            }
        }
        TransformOption::ClarkUnitHydrograph => {
            let tc_sec = (params.tc_hours * 3600.0).max(dt_seconds);
            let n_steps = (tc_sec / dt_seconds).ceil() as usize;
            let n_steps = n_steps.clamp(1, 100);

            // Standard HEC-HMS dimensionless time-area curve
            let mut cumulative_area = Vec::with_capacity(n_steps + 1);
            cumulative_area.push(0.0);
            for k in 1..=n_steps {
                let t_frac = ((k as f64 * dt_seconds) / tc_sec).min(1.0);
                let a = if t_frac <= 0.5 {
                    1.414 * t_frac.powf(1.5)
                } else {
                    1.0 - 1.414 * (1.0 - t_frac).powf(1.5)
                };
                cumulative_area.push(a.clamp(0.0, 1.0));
            }

            for k in 0..n_steps {
                let delta_a = (cumulative_area[k + 1] - cumulative_area[k]).max(0.0);
                let add_mm = delta_a * surface_runoff_mm;
                if k >= state.runoff_queue_mm.len() {
                    state.runoff_queue_mm.push(add_mm);
                } else {
                    state.runoff_queue_mm[k] += add_mm;
                }
            }

            let translated_inflow_mm = if !state.runoff_queue_mm.is_empty() {
                state.runoff_queue_mm.remove(0)
            } else {
                0.0
            };

            // Linear reservoir attenuation S = R * O
            let r_sec = (params.clark_r_hours * 3600.0).max(1.0);
            let c = (dt_seconds / (r_sec + 0.5 * dt_seconds)).clamp(0.0, 1.0);
            let total_avail = state.overland_storage_mm + translated_inflow_mm;
            let outflow_mm = (c * total_avail).clamp(0.0, total_avail);
            state.overland_storage_mm = (total_avail - outflow_mm).max(0.0);
            outflow_mm
        }
        TransformOption::CustomUnitHydrograph => {
            if params.uh_weights.is_empty() {
                return surface_runoff_mm;
            }

            let sum_w: f64 = params.uh_weights.iter().sum();
            if sum_w <= 0.0 {
                return surface_runoff_mm;
            }

            for (k, &w) in params.uh_weights.iter().enumerate() {
                let add_mm = (w / sum_w) * surface_runoff_mm;
                if k >= state.runoff_queue_mm.len() {
                    state.runoff_queue_mm.push(add_mm);
                } else {
                    state.runoff_queue_mm[k] += add_mm;
                }
            }

            if !state.runoff_queue_mm.is_empty() {
                state.runoff_queue_mm.remove(0)
            } else {
                0.0
            }
        }
        TransformOption::SwatSurfaceLag => {
            // SWAT surface runoff lag: Q = (Q_in + S_prev) * (1 - exp(-surlag * (dt_hours / tc_hours)))
            let tc_hours = params.tc_hours.max(0.1);
            let dt_hours = dt_seconds / 3600.0;
            let surlag = params.swat_surlag.max(0.1);
            let frac = 1.0 - (-surlag * (dt_hours / tc_hours)).exp();
            let total_avail = state.overland_storage_mm + surface_runoff_mm;
            let outflow_mm = (frac * total_avail).clamp(0.0, total_avail);
            state.overland_storage_mm = (total_avail - outflow_mm).max(0.0);
            outflow_mm
        }
        TransformOption::KinematicWave => {
            // Implicit kinematic wave overland sheet flow using Manning's equation:
            // continuity: d(h)/dt = -q/L, with q = (S0^(1/2) / n) * (h_m)^(5/3)
            // In mm depth over cell area:
            // h_new + alpha * (h_new)^(5/3) = h_avail
            // where alpha = (dt_seconds * S0^(1/2)) / (L * n * 100.0)
            let s0 = params.slope.max(1e-5);
            let n = params.overland_manning_n.clamp(0.005, 1.0);
            let l_m = params.flow_length_m.max(1.0);

            let alpha = (dt_seconds * s0.sqrt()) / (l_m * n * 100.0);
            let total_avail = state.overland_storage_mm + surface_runoff_mm;

            if total_avail <= 0.0 {
                state.overland_storage_mm = 0.0;
                return 0.0;
            }

            // Solve h + alpha * h^(5/3) = total_avail via Newton-Raphson
            let mut h = total_avail / (1.0 + alpha * total_avail.powf(2.0 / 3.0)).max(1.0);
            for _ in 0..8 {
                let h_clamped = h.clamp(0.0, total_avail);
                let f = h_clamped + alpha * h_clamped.powf(5.0 / 3.0) - total_avail;
                if f.abs() < 1e-12 {
                    break;
                }
                let df = 1.0 + (5.0 / 3.0) * alpha * h_clamped.powf(2.0 / 3.0);
                h = (h_clamped - f / df).clamp(0.0, total_avail);
            }

            let new_storage_mm = h.clamp(0.0, total_avail);
            let outflow_mm = (total_avail - new_storage_mm).max(0.0);
            state.overland_storage_mm = new_storage_mm;
            outflow_mm
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_transform_mass_conservation() {
        let mut params = HruParams::default();
        params.uh_lag_hours = 2.0;
        params.tc_hours = 3.0;
        params.clark_r_hours = 2.0;
        params.swat_surlag = 4.0;
        params.uh_weights = vec![0.2, 0.5, 0.3];

        for opt in [
            TransformOption::Passthrough,
            TransformOption::ScsUnitHydrograph,
            TransformOption::ClarkUnitHydrograph,
            TransformOption::CustomUnitHydrograph,
            TransformOption::SwatSurfaceLag,
            TransformOption::KinematicWave,
        ] {
            let mut state = HruState::default();
            let input_mm = 50.0;
            let dt = 3600.0;

            let mut total_out = 0.0;
            // Step 1: impulse input
            total_out += step_transform(input_mm, &mut state, &params, opt, dt);

            // Step 2..60: drain
            for _ in 0..60 {
                total_out += step_transform(0.0, &mut state, &params, opt, dt);
            }

            let remaining = state.overland_storage_mm + state.runoff_queue_mm.iter().sum::<f64>();
            let balance = (total_out + remaining) - input_mm;
            assert!(
                balance.abs() < 1e-10,
                "Transform conservation failed for {opt:?}: total_out={total_out}, remaining={remaining}, input={input_mm}"
            );
        }
    }
}

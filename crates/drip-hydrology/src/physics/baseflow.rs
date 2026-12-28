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

use crate::config::BaseflowOption;
use crate::types::{HruParams, HruState};

/// Compute vadose zone baseflow / interflow drainage from soil moisture into the channel.
/// Returns interflow_mm deducted from soil storage.
pub fn step_baseflow(
    state: &mut HruState,
    params: &HruParams,
    option: BaseflowOption,
    dt_seconds: f64,
) -> f64 {
    let num_layers = state.soil_moisture_fraction.len();
    if num_layers == 0 {
        return 0.0;
    }

    let bottom_idx = num_layers - 1;
    let thickness_mm = params.soil_layer_thickness_m.get(bottom_idx).copied().unwrap_or(1.0) * 1000.0;
    let phi = params.soil_porosity.get(bottom_idx).copied().unwrap_or(0.40);
    let theta_res = params.soil_residual_moisture.get(bottom_idx).copied().unwrap_or(0.04);
    let current_theta = state.soil_moisture_fraction[bottom_idx];

    let max_storage_mm = (phi - theta_res).max(1e-4) * thickness_mm;
    let current_storage_mm = ((current_theta - theta_res).max(0.0) * thickness_mm).min(max_storage_mm);

    let dt_days = dt_seconds / 86400.0;

    let baseflow_rate_mm_d = match option {
        BaseflowOption::Arno => {
            let d1 = params.arno_d1.max(0.0);
            let d2 = params.arno_d2.clamp(0.01, 0.99);
            let d3 = params.arno_d3.clamp(0.0, 1.0);
            let d4 = params.arno_d4.max(1.0);

            let s_frac = (current_storage_mm / max_storage_mm).clamp(0.0, 1.0);

            if s_frac <= d2 {
                (d1 * d3 / d2) * s_frac
            } else {
                // Continuous two-regime ARNO baseflow: equals d1*d3 at s_frac=d2 and d1 at s_frac=1.0
                let linear_part = d1 * d3;
                let non_linear_part = d1 * (1.0 - d3) * ((s_frac - d2) / (1.0 - d2)).powf(d4);
                linear_part + non_linear_part
            }
        }
        BaseflowOption::Topmodel => {
            let m = params.topmodel_m.max(1e-4);
            let ln_te = params.topmodel_ln_te;
            let ti_mean = params.topmodel_ti_mean;
            // Soil moisture deficit (meters)
            let s_def_m = ((max_storage_mm - current_storage_mm) * 1e-3).max(0.0);
            // TOPMODEL baseflow equation
            let q_b_m_d = (ln_te - ti_mean).exp() * (-s_def_m / m).exp();
            q_b_m_d * 1000.0
        }
        BaseflowOption::LinearReservoir => {
            let k = params.linear_interflow_k.max(0.0);
            k * current_storage_mm
        }
        BaseflowOption::PowerLaw => {
            let k = (params.linear_interflow_k * 0.1).max(0.0);
            let b = 1.5;
            k * current_storage_mm.powf(b)
        }
        BaseflowOption::WflowSbm => {
            // Topog_SBM lateral kinematic wave discharge q (m²/day) divided by flow length L (m) -> mm/day
            let f_kv = params.f_kv_decay_m.max(0.01);
            let slope = params.slope.max(0.001);
            let flow_len_m = params.flow_length_m.max(1.0);
            let kv0_m_d = params.soil_ksat_m_s.first().copied().unwrap_or(1e-5) * 86400.0;
            let s_frac = (current_storage_mm / max_storage_mm).clamp(0.0, 1.0);
            (kv0_m_d * slope / (f_kv * flow_len_m)) * 1000.0 * s_frac
        }
    };

    let pot_baseflow_mm = (baseflow_rate_mm_d * dt_days).max(0.0);
    let actual_baseflow_mm = pot_baseflow_mm.min(current_storage_mm);

    state.soil_moisture_fraction[bottom_idx] -= actual_baseflow_mm / thickness_mm;
    state.soil_moisture_fraction[bottom_idx] = state.soil_moisture_fraction[bottom_idx].clamp(0.0, phi);

    actual_baseflow_mm
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_baseflow_conservation() {
        let params = HruParams::default();

        for opt in [
            BaseflowOption::Arno,
            BaseflowOption::Topmodel,
            BaseflowOption::LinearReservoir,
            BaseflowOption::PowerLaw,
            BaseflowOption::WflowSbm,
        ] {
            let mut state = HruState {
                soil_moisture_fraction: smallvec::smallvec![0.30, 0.30, 0.35],
                ..Default::default()
            };
            let bottom_thick_mm = params.soil_layer_thickness_m.last().unwrap() * 1000.0;
            let initial_water = state.soil_moisture_fraction.last().unwrap() * bottom_thick_mm;

            let q_base = step_baseflow(&mut state, &params, opt, 86400.0);
            let final_water = state.soil_moisture_fraction.last().unwrap() * bottom_thick_mm;

            let diff = initial_water - (final_water + q_base);
            assert!(diff.abs() < 1e-12, "Baseflow conservation error: {diff}");
        }
    }
}

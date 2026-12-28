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

use crate::config::InfiltrationOption;
use crate::types::{HruParams, HruState};

/// Compute surface runoff and infiltrated water from liquid input (rain throughfall + snowmelt).
/// Returns (surface_runoff_mm, infiltrated_mm).
/// Conserves mass strictly: surface_runoff + infiltrated == liquid_input_mm.
pub fn step_infiltration(
    liquid_input_mm: f64,
    state: &mut HruState,
    params: &HruParams,
    option: InfiltrationOption,
    dt_seconds: f64,
) -> (f64, f64) {
    if liquid_input_mm <= 1e-9 {
        // Track consecutive dry period to reset event-based storm states between independent storms (>= 24 h dry)
        state.dry_seconds += dt_seconds;
        if state.dry_seconds >= 86400.0 {
            state.event_precip_mm = 0.0;
            state.initial_loss_satisfied_mm = 0.0;
            state.green_ampt_cum_infil_mm = 0.0;
        }
        return (0.0, 0.0);
    }
    state.dry_seconds = 0.0;

    let imp_frac = params.impervious_fraction.clamp(0.0, 1.0);
    let imp_runoff = liquid_input_mm * imp_frac;
    let pervious_input = liquid_input_mm - imp_runoff;

    if pervious_input <= 0.0 {
        return (imp_runoff, 0.0);
    }

    if option == InfiltrationOption::WflowSbm {
        let (perv_ro, perv_infil) =
            crate::physics::wflow::step_wflow_infiltration(pervious_input, state, params, dt_seconds);
        return (imp_runoff + perv_ro, perv_infil);
    }

    let mut total_porosity_mm = 0.0;
    let mut total_fc_mm = 0.0;
    let mut total_wp_mm = 0.0;
    let mut current_storage_mm = 0.0;

    for (i, &thickness_m) in params.soil_layer_thickness_m.iter().enumerate() {
        let thick_mm = thickness_m * 1000.0;
        let phi = params.soil_porosity.get(i).copied().unwrap_or(0.40);
        let fc = params.soil_field_capacity.get(i).copied().unwrap_or(0.28);
        let wp = params.soil_wilting_point.get(i).copied().unwrap_or(0.14);
        let theta = state.soil_moisture_fraction.get(i).copied().unwrap_or(0.20);
        total_porosity_mm += phi * thick_mm;
        total_fc_mm += fc * thick_mm;
        total_wp_mm += wp * thick_mm;
        current_storage_mm += theta.min(phi) * thick_mm;
    }

    let storage_deficit_mm = (total_porosity_mm - current_storage_mm).max(0.0);

    let runoff = match option {
        InfiltrationOption::VicVariableInfiltration => {
            // Liang et al. (1994) VIC-3L variable infiltration curve:
            // W_max = total soil storage capacity, i_m = (1 + b) * W_max
            let b = params.vic_b_infilt.max(1e-4);
            let w_max = total_porosity_mm.max(1e-4);
            let w = current_storage_mm.clamp(0.0, w_max);
            let i_m = (1.0 + b) * w_max;

            let i_0 = i_m * (1.0 - (1.0 - (w / w_max).min(1.0)).powf(1.0 / (1.0 + b)));

            let p = pervious_input;
            if i_0 + p < i_m {
                let term = (1.0 - (i_0 + p) / i_m).max(0.0);
                (p - w_max + w + w_max * term.powf(1.0 + b)).max(0.0)
            } else {
                (p - (w_max - w)).max(0.0)
            }
        }
        InfiltrationOption::GreenAmpt => {
            // Implicit cumulative Green-Ampt equation:
            // F_new - F_prev - psi * dtheta * ln((F_new + psi*dtheta) / (F_prev + psi*dtheta)) = Ksat * dt
            let ksat_mm_s = (params.green_ampt_ksat_mm_h / 3600.0).max(1e-7);
            let suction_mm = params.green_ampt_suction_mm.max(1.0);
            let top_phi = params.soil_porosity.first().copied().unwrap_or(0.40);
            let top_theta = state.soil_moisture_fraction.first().copied().unwrap_or(0.20);
            let delta_theta = (top_phi - top_theta).clamp(0.01, top_phi);

            let m = suction_mm * delta_theta;
            let f_prev = state.green_ampt_cum_infil_mm.max(0.0);
            let k_dt = ksat_mm_s * dt_seconds;

            // Solve g(F) = F - f_prev - m * ln((F + m) / (f_prev + m)) - k_dt = 0 via Newton-Raphson
            let mut f_new = f_prev + k_dt + (2.0 * k_dt * m).sqrt();
            for _ in 0..8 {
                let g = f_new - f_prev - m * ((f_new + m) / (f_prev + m)).ln() - k_dt;
                if g.abs() < 1e-10 {
                    break;
                }
                let dg = (f_new / (f_new + m)).max(1e-6);
                f_new = (f_new - g / dg).max(f_prev);
            }

            let f_cap_mm = (f_new - f_prev).max(0.0);
            let ro = if pervious_input > f_cap_mm {
                pervious_input - f_cap_mm
            } else {
                0.0
            };
            let actual_infil_est = (pervious_input - ro).min(storage_deficit_mm);
            state.green_ampt_cum_infil_mm += actual_infil_est;
            ro
        }
        InfiltrationOption::CurveNumber => {
            let cn = params.scs_curve_number.clamp(30.0, 99.0);
            let s_mm = (25400.0 / cn) - 254.0;
            let ia_mm = 0.2 * s_mm;

            let prev_cum_p = state.event_precip_mm;
            let new_cum_p = prev_cum_p + pervious_input;
            state.event_precip_mm = new_cum_p;

            let prev_pe = if prev_cum_p > ia_mm {
                ((prev_cum_p - ia_mm).powi(2) / (prev_cum_p - ia_mm + s_mm)).max(0.0)
            } else {
                0.0
            };
            let new_pe = if new_cum_p > ia_mm {
                ((new_cum_p - ia_mm).powi(2) / (new_cum_p - ia_mm + s_mm)).max(0.0)
            } else {
                0.0
            };

            (new_pe - prev_pe).clamp(0.0, pervious_input)
        }
        InfiltrationOption::InitialConstant => {
            let init_deficit = (params.initial_loss_mm - state.initial_loss_satisfied_mm).max(0.0);
            let absorbed_init = pervious_input.min(init_deficit);
            state.initial_loss_satisfied_mm += absorbed_init;
            let rem = pervious_input - absorbed_init;
            let cap_rate_mm_s = (params.constant_loss_rate_mm_h / 3600.0).max(0.0);
            let max_const_infil = cap_rate_mm_s * dt_seconds;
            if rem > max_const_infil {
                rem - max_const_infil
            } else {
                0.0
            }
        }
        InfiltrationOption::NoahMpSchaake => {
            // Noah-MP / WRF-Hydro OPT_RUN=3 Schaake (1996) infiltration
            let ksat_m_s = params.soil_ksat_m_s.first().copied().unwrap_or(2e-6);
            let k_ref = 2e-6; // Standard Noah reference hydraulic conductivity
            let dt_days = dt_seconds / 86400.0;
            let refkdt = params.noah_refkdt.max(0.1);
            let kdt = refkdt * (ksat_m_s / k_ref);
            let i_max = storage_deficit_mm * (1.0 - (-kdt * dt_days).exp());
            let p = pervious_input;
            if p + i_max > 0.0 {
                (p.powi(2) / (p + i_max)).clamp(0.0, p)
            } else {
                0.0
            }
        }
        InfiltrationOption::SwatCurveNumber => {
            // SWAT continuous soil-water retention scaling (Neitsch et al., 2011)
            // CN1 (dry) and CN3 (wet) derived from CN2; retention S(SW) interpolates between S1 and S3
            let cn2 = params.scs_curve_number.clamp(35.0, 98.0);
            let cn1 = (cn2 - (20.0 * (100.0 - cn2)) / (100.0 - cn2 + (2.533 - 0.0636 * (100.0 - cn2)).exp()))
                .clamp(1.0, cn2);
            let cn3 = (cn2 * (0.00673 * (100.0 - cn2)).exp()).clamp(cn2, 99.5);
            let s1 = (25400.0 / cn1) - 254.0;
            let s3 = (25400.0 / cn3) - 254.0;

            let avail_span = (total_porosity_mm - total_wp_mm).max(1.0);
            let sw_frac = ((current_storage_mm - total_wp_mm) / avail_span).clamp(0.0, 1.0);
            let s_cur = (s1 - (s1 - s3) * sw_frac).max(s3.max(1.0));
            let ia = 0.2 * s_cur;
            let p = pervious_input;
            if p > ia {
                ((p - ia).powi(2) / (p - ia + s_cur)).clamp(0.0, p)
            } else {
                0.0
            }
        }
        InfiltrationOption::TopmodelSaturation => {
            // TOPMODEL variable saturated source area saturation excess
            let m = params.topmodel_m.max(1e-4);
            let s_def_m = (storage_deficit_mm * 1e-3).max(0.0);
            let a_c = (-s_def_m / m).exp().clamp(0.0, 1.0);
            let q_sat = pervious_input * a_c;

            // Infiltration excess on remaining unsaturated area
            let ksat_m_s = params.soil_ksat_m_s.first().copied().unwrap_or(1e-5);
            let max_infil_mm = ksat_m_s * 1000.0 * dt_seconds;
            let q_unsat = (pervious_input - max_infil_mm).max(0.0) * (1.0 - a_c);

            (q_sat + q_unsat).clamp(0.0, pervious_input)
        }
        InfiltrationOption::HbvBeta => {
            // HBV-96 beta soil routine: dQ = P * (SM / FC)^beta
            let sw_frac = if total_fc_mm > 0.0 {
                (current_storage_mm / total_fc_mm).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let beta = params.hbv_beta.max(0.5);
            let frac = sw_frac.powf(beta).clamp(0.0, 1.0);
            pervious_input * frac
        }
        InfiltrationOption::Richards1DFiniteVol => {
            // 1D finite-volume Darcy-Buckingham surface boundary flux into Layer 0:
            // q_max = K_eff * (|psi(theta_0)| / (0.5 * dz_0) + 1)
            let ksat_mm_s = params.soil_ksat_m_s.first().copied().unwrap_or(1e-5) * 1000.0;
            let top_phi = params.soil_porosity.first().copied().unwrap_or(0.40);
            let top_res = params.soil_residual_moisture.first().copied().unwrap_or(0.05);
            let top_theta = state.soil_moisture_fraction.first().copied().unwrap_or(0.20);
            let top_thick_m = params.soil_layer_thickness_m.first().copied().unwrap_or(0.1).max(0.01);
            let lambda = params.soil_brooks_corey_lambda.first().copied().unwrap_or(0.25).max(0.05);

            let s_eff = ((top_theta - top_res) / (top_phi - top_res).max(1e-4)).clamp(0.01, 1.0);
            let k_theta_mm_s = ksat_mm_s * s_eff.powf((2.0 + 3.0 * lambda) / lambda);
            // Geometric mean interface conductivity between ponded surface (Ksat) and Layer 0 node (K(theta))
            let k_eff_mm_s = (ksat_mm_s * k_theta_mm_s).sqrt();
            // Brooks-Corey matric suction head in meters at Layer 0 midpoint
            let psi_m = (params.air_entry_pressure_head_cm.max(1.0) * 0.01) / s_eff.powf(1.0 / lambda);
            let psi_capped_m = psi_m.min(10.0);
            let grad = psi_capped_m / (0.5 * top_thick_m) + 1.0;
            let max_flux_mm = (k_eff_mm_s * grad * dt_seconds).max(0.0);

            if pervious_input > max_flux_mm {
                pervious_input - max_flux_mm
            } else {
                0.0
            }
        }
        InfiltrationOption::WflowSbm => unreachable!(),
    };

    // Prevent soil moisture overflow beyond physical porosity
    let actual_pervious_runoff = runoff.clamp(0.0, pervious_input);
    let mut infiltrated = pervious_input - actual_pervious_runoff;

    // If infiltrated exceeds storage deficit, excess becomes saturation overland flow
    if infiltrated > storage_deficit_mm {
        let spill = infiltrated - storage_deficit_mm;
        infiltrated = storage_deficit_mm;
        (imp_runoff + actual_pervious_runoff + spill, infiltrated)
    } else {
        (imp_runoff + actual_pervious_runoff, infiltrated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_infiltration_mass_conservation() {
        let params = HruParams::default();
        let mut state = HruState::default();
        let liquid_in = 45.0;

        for opt in [
            InfiltrationOption::VicVariableInfiltration,
            InfiltrationOption::GreenAmpt,
            InfiltrationOption::CurveNumber,
            InfiltrationOption::InitialConstant,
            InfiltrationOption::NoahMpSchaake,
            InfiltrationOption::SwatCurveNumber,
            InfiltrationOption::TopmodelSaturation,
            InfiltrationOption::HbvBeta,
            InfiltrationOption::Richards1DFiniteVol,
            InfiltrationOption::WflowSbm,
        ] {
            let (runoff, infil) = step_infiltration(liquid_in, &mut state, &params, opt, 3600.0);
            assert!(
                (runoff + infil - liquid_in).abs() < 1e-12,
                "Infiltration conservation failed for {opt:?}: runoff={runoff}, infil={infil}"
            );
            assert!(runoff >= 0.0);
            assert!(infil >= 0.0);
        }
    }
}

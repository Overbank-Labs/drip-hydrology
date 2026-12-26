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

use crate::config::PercolationOption;
use crate::types::{HruParams, HruState, SoilVec};
use smallvec::smallvec;

/// Step vertical unsaturated soil percolation through the soil profile.
/// Infiltrated water enters layer 0; drainage from layer L-1 becomes deep groundwater recharge.
/// Returns (percolation_fluxes_mm, deep_recharge_mm).
/// Conserves mass strictly.
pub fn step_percolation(
    infiltrated_mm: f64,
    state: &mut HruState,
    params: &HruParams,
    option: PercolationOption,
    dt_seconds: f64,
) -> (SoilVec, f64) {
    if option == PercolationOption::WflowSbm {
        return crate::physics::wflow::step_wflow_percolation(infiltrated_mm, state, params, dt_seconds);
    }

    let num_layers = state.soil_moisture_fraction.len();
    if num_layers == 0 {
        return (SoilVec::new(), infiltrated_mm);
    }

    let mut percolation_fluxes = smallvec![0.0; num_layers];
    let mut inflow_mm = infiltrated_mm;

    for i in 0..num_layers {
        let thickness_mm = params.soil_layer_thickness_m.get(i).copied().unwrap_or(0.3) * 1000.0;
        let phi = params.soil_porosity.get(i).copied().unwrap_or(0.40);
        let theta_res = params.soil_residual_moisture.get(i).copied().unwrap_or(0.05);
        let theta_fc = params.soil_field_capacity.get(i).copied().unwrap_or(0.28);
        let ksat_mm_s = params.soil_ksat_m_s.get(i).copied().unwrap_or(1e-5) * 1000.0;

        // Add inflow to this layer
        let mut current_water_mm = state.soil_moisture_fraction[i] * thickness_mm + inflow_mm;
        let max_water_mm = phi * thickness_mm;
        let fc_water_mm = theta_fc * thickness_mm;

        let total_drain_mm = match option {
            PercolationOption::BrooksCorey | PercolationOption::VanGenuchten => {
                // Sub-step nonlinear hydraulic conductivity drainage (max 1-hour sub-steps)
                let n_sub = (dt_seconds / 3600.0).ceil().clamp(1.0, 24.0) as usize;
                let sub_dt = dt_seconds / n_sub as f64;
                let mut accum_drain = 0.0;

                for _ in 0..n_sub {
                    let drainable_mm = (current_water_mm - fc_water_mm).max(0.0);
                    if drainable_mm <= 1e-12 {
                        break;
                    }
                    let se = ((current_water_mm / thickness_mm - theta_res)
                        / (phi - theta_res).max(1e-4))
                    .clamp(0.0, 1.0);
                    let drain_rate_mm_s = match option {
                        PercolationOption::BrooksCorey => {
                            let lambda = params
                                .soil_brooks_corey_lambda
                                .get(i)
                                .copied()
                                .unwrap_or(0.25)
                                .max(0.01);
                            let exponent = (2.0 + 3.0 * lambda) / lambda;
                            ksat_mm_s * se.powf(exponent)
                        }
                        PercolationOption::VanGenuchten => {
                            let n = params
                                .soil_van_genuchten_n
                                .get(i)
                                .copied()
                                .unwrap_or(1.5)
                                .max(1.05);
                            let m = 1.0 - 1.0 / n;
                            let term = (1.0 - (1.0 - se.powf(1.0 / m)).powf(m)).max(0.0);
                            ksat_mm_s * se.sqrt() * term.powi(2)
                        }
                        _ => unreachable!(),
                    };
                    let step_drain = (drain_rate_mm_s * sub_dt).clamp(0.0, drainable_mm);
                    current_water_mm -= step_drain;
                    accum_drain += step_drain;
                }
                accum_drain
            }
            PercolationOption::LinearBucket => {
                let drainable_mm = (current_water_mm - fc_water_mm).max(0.0);
                if drainable_mm > 0.0 {
                    let k_drain = (ksat_mm_s * 0.1 / thickness_mm.max(1.0)).max(1e-7);
                    let frac = 1.0 - (-k_drain * dt_seconds).exp();
                    let drain = (drainable_mm * frac).clamp(0.0, drainable_mm);
                    current_water_mm -= drain;
                    drain
                } else {
                    0.0
                }
            }
            PercolationOption::SwatStorageRouting => {
                // SWAT travel time percolation: perc = (SW - FC) * (1 - exp(-dt / TT))
                let drainable_mm = (current_water_mm - fc_water_mm).max(0.0);
                if drainable_mm > 0.0 {
                    let drainable_porosity = (phi - theta_fc).max(0.01);
                    let tt_sec = (drainable_porosity * thickness_mm / ksat_mm_s.max(1e-6)).max(10.0);
                    let frac = 1.0 - (-dt_seconds / tt_sec).exp();
                    let drain = (frac * drainable_mm).clamp(0.0, drainable_mm);
                    current_water_mm -= drain;
                    drain
                } else {
                    0.0
                }
            }
            PercolationOption::WflowSbm => unreachable!(),
        };

        // Check if layer still overflows max porosity
        if current_water_mm > max_water_mm {
            let overflow = current_water_mm - max_water_mm;
            current_water_mm = max_water_mm;
            percolation_fluxes[i] = total_drain_mm + overflow;
        } else {
            percolation_fluxes[i] = total_drain_mm;
        }

        state.soil_moisture_fraction[i] = (current_water_mm / thickness_mm).clamp(0.0, phi);
        inflow_mm = percolation_fluxes[i];
    }

    let deep_recharge_mm = percolation_fluxes.last().copied().unwrap_or(0.0);
    (percolation_fluxes, deep_recharge_mm)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_percolation_conservation() {
        let params = HruParams::default();
        let infil = 30.0;

        for opt in [
            PercolationOption::BrooksCorey,
            PercolationOption::VanGenuchten,
            PercolationOption::LinearBucket,
            PercolationOption::SwatStorageRouting,
            PercolationOption::WflowSbm,
        ] {
            let mut state = HruState {
                soil_moisture_fraction: smallvec![0.35, 0.30, 0.25],
                ..Default::default()
            };

            let initial_soil_water: f64 = state
                .soil_moisture_fraction
                .iter()
                .zip(&params.soil_layer_thickness_m)
                .map(|(theta, thick)| theta * thick * 1000.0)
                .sum();

            let (_fluxes, deep_recharge) =
                step_percolation(infil, &mut state, &params, opt, 86400.0);

            let final_soil_water: f64 = state
                .soil_moisture_fraction
                .iter()
                .zip(&params.soil_layer_thickness_m)
                .map(|(theta, thick)| theta * thick * 1000.0)
                .sum();

            let diff = (initial_soil_water + infil) - (final_soil_water + deep_recharge);
            assert!(
                diff.abs() < 1e-10,
                "Percolation conservation failed for {opt:?}: diff={diff}"
            );
        }
    }
}

use crate::config::InfiltrationOption;
use crate::types::{HruParams, HruState};

/// Compute surface runoff and infiltrated water from liquid input (rain throughfall + snowmelt).
/// Returns (surface_runoff_mm, infiltrated_mm).
/// Conserves mass strictly: surface_runoff + infiltrated == liquid_input_mm.
pub fn step_infiltration(
    liquid_input_mm: f64,
    state: &HruState,
    params: &HruParams,
    option: InfiltrationOption,
    dt_seconds: f64,
) -> (f64, f64) {
    if liquid_input_mm <= 0.0 {
        return (0.0, 0.0);
    }

    let mut total_porosity_mm = 0.0;
    let mut current_storage_mm = 0.0;

    for (i, &thickness_m) in params.soil_layer_thickness_m.iter().enumerate() {
        let thick_mm = thickness_m * 1000.0;
        let phi = params.soil_porosity.get(i).copied().unwrap_or(0.40);
        let theta = state.soil_moisture_fraction.get(i).copied().unwrap_or(0.20);
        total_porosity_mm += phi * thick_mm;
        current_storage_mm += theta.min(phi) * thick_mm;
    }

    let storage_deficit_mm = (total_porosity_mm - current_storage_mm).max(0.0);

    let runoff = match option {
        InfiltrationOption::VicVariableInfiltration => {
            let b = params.vic_b_infilt.max(1e-4);
            let w_max = total_porosity_mm * (1.0 + b);
            let w = current_storage_mm.clamp(0.0, w_max * 0.9999);
            let i_m = (1.0 + b) * w_max;

            // Point infiltration capacity corresponding to current moisture
            let i_0 = i_m * (1.0 - (1.0 - w / w_max).powf(1.0 / (1.0 + b)));

            let p = liquid_input_mm;
            if i_0 + p < i_m {
                let term = 1.0 - (i_0 + p) / i_m;
                (p - w_max + w + w_max * term.powf(1.0 + b)).max(0.0)
            } else {
                (p - (w_max - w)).max(0.0)
            }
        }
        InfiltrationOption::GreenAmpt => {
            // Horton / Green-Ampt infiltration capacity
            let ksat_mm_s = (params.green_ampt_ksat_mm_h / 3600.0).max(1e-7);
            let suction_mm = params.green_ampt_suction_mm.max(1.0);
            let top_phi = params.soil_porosity.first().copied().unwrap_or(0.40);
            let top_theta = state.soil_moisture_fraction.first().copied().unwrap_or(0.20);
            let delta_theta = (top_phi - top_theta).clamp(0.01, top_phi);

            // Cumulative infiltration estimate
            let f_cumulative = (current_storage_mm * 0.2).max(1.0);
            let f_cap_rate_mm_s = ksat_mm_s * (1.0 + (suction_mm * delta_theta) / f_cumulative);
            let f_cap_mm = f_cap_rate_mm_s * dt_seconds;

            if liquid_input_mm > f_cap_mm {
                liquid_input_mm - f_cap_mm
            } else {
                0.0
            }
        }
        InfiltrationOption::CurveNumber => {
            let cn = params.scs_curve_number.clamp(30.0, 99.0);
            let s_mm = (25400.0 / cn) - 254.0;
            let ia_mm = 0.2 * s_mm;
            let p = liquid_input_mm;

            if p > ia_mm {
                ((p - ia_mm).powi(2) / (p - ia_mm + s_mm)).max(0.0)
            } else {
                0.0
            }
        }
        InfiltrationOption::Richards1DFiniteVol => {
            let ksat_m_s = params.soil_ksat_m_s.first().copied().unwrap_or(1e-5);
            let top_phi = params.soil_porosity.first().copied().unwrap_or(0.40);
            let top_theta = state.soil_moisture_fraction.first().copied().unwrap_or(0.20);
            let top_thick_m = params.soil_layer_thickness_m.first().copied().unwrap_or(0.1);

            let s_eff = (top_theta / top_phi).clamp(0.01, 1.0);
            // Brooks-Corey / Campbell conductivity
            let k_theta_mm_s = ksat_m_s * 1000.0 * s_eff.powi(3);
            let grad = (1.0 - s_eff) * (1.0 / top_thick_m) + 1.0;
            let max_flux_mm = (k_theta_mm_s * grad * dt_seconds).max(0.1);

            if liquid_input_mm > max_flux_mm {
                liquid_input_mm - max_flux_mm
            } else {
                0.0
            }
        }
    };

    // Prevent soil moisture overflow beyond physical porosity
    let actual_runoff = runoff.clamp(0.0, liquid_input_mm);
    let mut infiltrated = liquid_input_mm - actual_runoff;

    // If infiltrated exceeds storage deficit, excess becomes saturation overland flow
    if infiltrated > storage_deficit_mm {
        let spill = infiltrated - storage_deficit_mm;
        infiltrated = storage_deficit_mm;
        (actual_runoff + spill, infiltrated)
    } else {
        (actual_runoff, infiltrated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_infiltration_mass_conservation() {
        let params = HruParams::default();
        let state = HruState::default();
        let liquid_in = 45.0;

        for opt in [
            InfiltrationOption::VicVariableInfiltration,
            InfiltrationOption::GreenAmpt,
            InfiltrationOption::CurveNumber,
            InfiltrationOption::Richards1DFiniteVol,
        ] {
            let (runoff, infil) = step_infiltration(liquid_in, &state, &params, opt, 3600.0);
            assert!(
                (runoff + infil - liquid_in).abs() < 1e-12,
                "Infiltration conservation failed for {opt:?}: runoff={runoff}, infil={infil}"
            );
            assert!(runoff >= 0.0);
            assert!(infil >= 0.0);
        }
    }
}

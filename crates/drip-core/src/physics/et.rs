use crate::config::EtOption;
use crate::types::{Forcing, HruParams, HruState};

/// Compute Potential Evapotranspiration (PET) in mm over the timestep.
/// Uses monthly surface albedo for dynamic solar radiation absorption.
pub fn compute_pet(
    forcing: &Forcing,
    params: &HruParams,
    option: EtOption,
    dt_seconds: f64,
    month_idx: usize,
) -> f64 {
    let dt_days = dt_seconds / 86400.0;
    let albedo = if params.monthly_albedo.len() == 12 {
        params.monthly_albedo[month_idx.min(11)].clamp(0.02, 0.90)
    } else {
        0.23
    };

    match option {
        EtOption::Passthrough => {
            if let Some(pet) = forcing.pet_mm {
                pet.max(0.0)
            } else {
                // Fallback to Hargreaves if none supplied
                compute_pet(forcing, params, EtOption::Hargreaves, dt_seconds, month_idx)
            }
        }
        EtOption::Hargreaves => {
            // Extraterrestrial radiation approximation from latitude
            let lat = params.latitude_rad;
            let solar_declination = 0.409 * (2.0 * std::f64::consts::PI / 365.0 * 172.0 - 1.39).sin();
            let sunset_hour_angle = (-lat.tan() * solar_declination.tan()).clamp(-1.0, 1.0).acos();
            let dr = 1.0 + 0.033 * (2.0 * std::f64::consts::PI / 365.0 * 172.0).cos();
            // Ra in MJ / (m² · day)
            let gsc = 0.0820; // MJ / (m² · min)
            let ra_mj_m2_d = (24.0 * 60.0 / std::f64::consts::PI)
                * gsc
                * dr
                * (sunset_hour_angle * lat.sin() * solar_declination.sin()
                    + lat.cos() * solar_declination.cos() * sunset_hour_angle.sin());

            let t_range = (forcing.temp_max_c - forcing.temp_min_c).max(0.0);
            let t_mean = forcing.temp_c;
            let pet_mm_day = 0.0023 * 0.408 * ra_mj_m2_d * (t_mean + 17.8).max(0.0) * t_range.sqrt();
            (pet_mm_day * dt_days).max(0.0)
        }
        EtOption::PriestleyTaylor => {
            // Slope of saturation vapor pressure curve Delta (kPa / °C)
            let t = forcing.temp_c;
            let delta = 4098.0 * (0.6108 * (17.27 * t / (t + 237.3)).exp()) / (t + 237.3).powi(2);
            // Psychrometric constant gamma (kPa / °C)
            let gamma = 0.067;
            // Net radiation Rn (MJ / m² over timestep) using dynamic monthly albedo
            let rn_mj = forcing.solar_rad_w_m2 * dt_seconds * 1e-6 * (1.0 - albedo);
            let alpha_pt = 1.26;
            let lambda = 2.45; // MJ / kg (mm)
            let pet = alpha_pt * (delta / (delta + gamma)) * (rn_mj / lambda);
            pet.max(0.0)
        }
        EtOption::PenmanMonteith => {
            // FAO-56 Penman-Monteith with dynamic monthly albedo
            let t = forcing.temp_c;
            let es = 0.61078 * (17.27 * t / (t + 237.3)).exp();
            let ea = forcing.vapor_pressure_kpa.min(es);
            let vpd = (es - ea).max(0.0);
            let delta = 4098.0 * es / (t + 237.3).powi(2);
            let gamma = 0.067;
            let rn_mj_day = (forcing.solar_rad_w_m2 * (1.0 - albedo) * 86400.0) * 1e-6;
            let u2 = forcing.wind_speed_m_s.max(0.1);

            let numerator = 0.408 * delta * rn_mj_day + gamma * (900.0 / (t + 273.15)) * u2 * vpd;
            let denominator = delta + gamma * (1.0 + 0.34 * u2);
            let pet_mm_day = (numerator / denominator).max(0.0);
            pet_mm_day * dt_days
        }
    }
}

/// Evaporate from wet canopy first, then extract soil evaporation and plant transpiration from soil moisture.
/// Uses Beer-Lambert canopy extinction from monthly LAI to partition soil evaporation vs plant transpiration.
/// Returns (canopy_evap_mm, soil_evap_mm, transpiration_mm).
pub fn partition_aet(
    pet_mm: f64,
    state: &mut HruState,
    params: &HruParams,
    month_idx: usize,
) -> (f64, f64, f64) {
    if pet_mm <= 0.0 {
        return (0.0, 0.0, 0.0);
    }

    // 1. Canopy evaporation
    let canopy_evap = pet_mm.min(state.canopy_storage_mm);
    state.canopy_storage_mm -= canopy_evap;
    let mut remaining_pet = pet_mm - canopy_evap;

    if remaining_pet <= 0.0 || state.soil_moisture_fraction.is_empty() {
        return (canopy_evap, 0.0, 0.0);
    }

    // Dynamic Beer-Lambert canopy fraction from monthly LAI
    let cur_lai = if params.monthly_lai.len() == 12 {
        params.monthly_lai[month_idx.min(11)].max(0.0)
    } else {
        2.0
    };
    let f_veg = (1.0 - (-0.5 * cur_lai).exp()).clamp(0.05, 0.95);

    // 2. Top layer soil evaporation
    let top_layer_thickness_mm = params.soil_layer_thickness_m.first().copied().unwrap_or(0.1) * 1000.0;
    let top_theta = state.soil_moisture_fraction[0];
    let top_theta_res = params.soil_residual_moisture.first().copied().unwrap_or(0.05);
    let top_theta_fc = params.soil_field_capacity.first().copied().unwrap_or(0.30);

    let soil_evap_avail_mm = ((top_theta - top_theta_res).max(0.0) * top_layer_thickness_mm).max(0.0);
    let soil_evap_factor = ((top_theta - top_theta_res) / (top_theta_fc - top_theta_res).max(1e-4)).clamp(0.0, 1.0);
    let soil_evap_demand = remaining_pet * (1.0 - f_veg) * soil_evap_factor;
    let actual_soil_evap = soil_evap_demand.min(soil_evap_avail_mm);

    state.soil_moisture_fraction[0] -= actual_soil_evap / top_layer_thickness_mm;
    remaining_pet -= actual_soil_evap;

    // 3. Transpiration from root zone (across all soil layers)
    let num_layers = state.soil_moisture_fraction.len();
    let mut actual_transpiration = 0.0;

    for i in 0..num_layers {
        if remaining_pet <= 0.0 {
            break;
        }
        let thickness_mm = params.soil_layer_thickness_m.get(i).copied().unwrap_or(0.3) * 1000.0;
        let theta = state.soil_moisture_fraction[i];
        let theta_wp = params.soil_wilting_point.get(i).copied().unwrap_or(0.15);
        let theta_fc = params.soil_field_capacity.get(i).copied().unwrap_or(0.30);

        let trans_factor = if params.feddes_reduction_flag {
            let phi = params.soil_porosity.get(i).copied().unwrap_or(0.40);
            let theta_res = params.soil_residual_moisture.get(i).copied().unwrap_or(0.05);
            let lambda = params.soil_brooks_corey_lambda.get(i).copied().unwrap_or(0.25);
            let h_cm = crate::physics::wflow::brooks_corey_pressure_head(
                theta,
                phi,
                theta_res,
                lambda,
                params.air_entry_pressure_head_cm,
            );
            crate::physics::wflow::feddes_water_uptake_reduction(h_cm, remaining_pet, params)
        } else {
            ((theta - theta_wp) / (theta_fc - theta_wp).max(1e-4)).clamp(0.0, 1.0)
        };
        let avail_mm = ((theta - theta_wp).max(0.0) * thickness_mm).max(0.0);

        // Layer-specific root fraction distribution (VIC/SWAT land cover weighting)
        let root_frac = params
            .root_fractions
            .get(i)
            .copied()
            .unwrap_or_else(|| 1.0 / (i + 1) as f64);
        if root_frac <= 0.0 {
            continue;
        }
        let layer_demand = remaining_pet * f_veg * trans_factor * root_frac;
        let layer_trans = layer_demand.min(avail_mm).min(remaining_pet);

        state.soil_moisture_fraction[i] -= layer_trans / thickness_mm;
        actual_transpiration += layer_trans;
        remaining_pet -= layer_trans;
    }

    (canopy_evap, actual_soil_evap, actual_transpiration)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_et_positive_and_aet_conservation() {
        let params = HruParams::default();
        let forcing = Forcing {
            temp_c: 20.0,
            temp_min_c: 12.0,
            temp_max_c: 28.0,
            solar_rad_w_m2: 250.0,
            vapor_pressure_kpa: 1.5,
            wind_speed_m_s: 2.5,
            ..Default::default()
        };

        for opt in [
            EtOption::Hargreaves,
            EtOption::PriestleyTaylor,
            EtOption::PenmanMonteith,
        ] {
            let pet = compute_pet(&forcing, &params, opt, 86400.0, 6);
            assert!(pet > 0.0, "PET should be positive for {opt:?}");
        }

        let mut state = HruState {
            canopy_storage_mm: 1.0,
            soil_moisture_fraction: vec![0.30, 0.28, 0.26],
            ..Default::default()
        };
        let (c_evap, s_evap, trans) = partition_aet(5.0, &mut state, &params, 6);
        assert!(c_evap <= 1.0);
        assert!(c_evap + s_evap + trans <= 5.0);
    }
}

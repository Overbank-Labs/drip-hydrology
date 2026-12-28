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

use crate::config::EtOption;
use crate::types::{Forcing, HruParams, HruState};

/// Compute extraterrestrial radiation Ra in MJ / (m² · day) for latitude and day of year (FAO-56 Eq. 21).
fn extraterrestrial_radiation_mj_m2_d(lat_rad: f64, day_of_year: f64) -> f64 {
    let j = day_of_year.clamp(1.0, 366.0);
    let solar_declination = 0.409 * (2.0 * std::f64::consts::PI / 365.0 * j - 1.39).sin();
    let sunset_hour_angle = (-lat_rad.tan() * solar_declination.tan()).clamp(-1.0, 1.0).acos();
    let dr = 1.0 + 0.033 * (2.0 * std::f64::consts::PI / 365.0 * j).cos();
    let gsc = 0.0820; // MJ / (m² · min)
    ((24.0 * 60.0 / std::f64::consts::PI)
        * gsc
        * dr
        * (sunset_hour_angle * lat_rad.sin() * solar_declination.sin()
            + lat_rad.cos() * solar_declination.cos() * sunset_hour_angle.sin()))
    .max(0.0)
}

/// Psychrometric constant gamma (kPa / °C) adjusted for elevation (FAO-56 Eq. 7-8).
fn psychrometric_constant(elevation_m: f64) -> f64 {
    let z = elevation_m.clamp(-500.0, 9000.0);
    let p_atm = 101.3 * ((293.0 - 0.0065 * z) / 293.0).powf(5.26);
    0.000665 * p_atm
}

/// Compute solar day-length in hours and normalized diurnal solar weight w(hour) whose 24-hour mean is 1.0.
/// Returns (day_length_hours, diurnal_weight). At night (|hour - 12| >= day_length / 2), weight is 0.0.
fn diurnal_solar_weight(lat_rad: f64, day_of_year: f64, hour_of_day: f64) -> (f64, f64) {
    let j = day_of_year.clamp(1.0, 366.0);
    let solar_declination = 0.409 * (2.0 * std::f64::consts::PI / 365.0 * j - 1.39).sin();
    let ws = (-lat_rad.tan() * solar_declination.tan()).clamp(-1.0, 1.0).acos();
    let day_len_h = (24.0 * ws / std::f64::consts::PI).clamp(0.0, 24.0);
    if day_len_h <= 1e-3 {
        return (0.0, 0.0);
    }
    let h = hour_of_day.rem_euclid(24.0);
    let dt_noon = (h - 12.0).abs();
    let half_day = 0.5 * day_len_h;
    if dt_noon >= half_day {
        (day_len_h, 0.0)
    } else {
        // Half-cosine profile peaking at solar noon (12:00); exact 24h average = 1.0
        let w = (std::f64::consts::FRAC_PI_2 * (24.0 / day_len_h))
            * (std::f64::consts::PI * (h - 12.0) / day_len_h).cos();
        (day_len_h, w.max(0.0))
    }
}

/// Net radiation Rn in MJ / (m² · day) including FAO-56 Eq. 39 net outgoing longwave radiation Rnl.
fn net_radiation_mj_m2_d(
    forcing: &Forcing,
    params: &HruParams,
    albedo: f64,
    day_of_year: f64,
    dt_seconds: f64,
) -> f64 {
    let rs_mj_day = (forcing.solar_rad_w_m2.max(0.0) * 86400.0) * 1e-6;
    let rns = (1.0 - albedo) * rs_mj_day;

    let ra_daily = extraterrestrial_radiation_mj_m2_d(params.latitude_rad, day_of_year);
    let ra_eff = if dt_seconds < 86400.0 {
        if let Some(hour) = forcing.hour_of_day {
            let (_, w) = diurnal_solar_weight(params.latitude_rad, day_of_year, hour);
            ra_daily * w
        } else {
            ra_daily
        }
    } else {
        ra_daily
    };
    let rso = (0.75 + 2.0e-5 * params.elevation_m.max(0.0)) * ra_eff;
    let rs_rso = if rso > 1.0 {
        (rs_mj_day / rso).clamp(0.3, 1.0)
    } else {
        0.5
    };

    let t_max_k = forcing.temp_max_c + 273.15;
    let t_min_k = forcing.temp_min_c + 273.15;
    let ea = forcing.vapor_pressure_kpa.max(0.05);
    let sigma = 4.903e-9; // MJ K^-4 m^-2 day^-1
    let rnl = sigma
        * 0.5
        * (t_max_k.powi(4) + t_min_k.powi(4))
        * (0.34 - 0.14 * ea.sqrt()).max(0.02)
        * (1.35 * rs_rso - 0.35);

    (rns - rnl.max(0.0)).max(0.0)
}

/// Compute Potential Evapotranspiration (PET) in mm over the timestep.
/// Uses monthly surface albedo, exact day-of-year extraterrestrial radiation, sub-daily diurnal
/// weighting when `hour_of_day` is provided, elevation-adjusted psychrometric constant, and FAO-56 Rnl.
pub fn compute_pet(
    forcing: &Forcing,
    params: &HruParams,
    option: EtOption,
    dt_seconds: f64,
    month_idx: usize,
) -> f64 {
    let dt_days = dt_seconds / 86400.0;
    let doy = forcing
        .day_of_year
        .unwrap_or_else(|| (month_idx.min(11) as f64) * 30.4375 + 15.2);
    let albedo = params.monthly_albedo[month_idx.min(11)].clamp(0.02, 0.90);

    match option {
        EtOption::Passthrough => {
            if let Some(pet) = forcing.pet_mm {
                pet.max(0.0)
            } else {
                compute_pet(forcing, params, EtOption::Hargreaves, dt_seconds, month_idx)
            }
        }
        EtOption::Hargreaves => {
            let ra_mj_m2_d = extraterrestrial_radiation_mj_m2_d(params.latitude_rad, doy);
            let t_range = (forcing.temp_max_c - forcing.temp_min_c).max(0.0);
            let t_mean = forcing.temp_c;
            let mut pet_mm_day =
                0.0023 * 0.408 * ra_mj_m2_d * (t_mean + 17.8).max(0.0) * t_range.sqrt();
            if dt_seconds < 86400.0 {
                if let Some(hour) = forcing.hour_of_day {
                    let (_, w) = diurnal_solar_weight(params.latitude_rad, doy, hour);
                    pet_mm_day *= w;
                }
            }
            (pet_mm_day * dt_days).max(0.0)
        }
        EtOption::PriestleyTaylor => {
            let t = forcing.temp_c;
            let delta = 4098.0 * (0.6108 * (17.27 * t / (t + 237.3)).exp()) / (t + 237.3).powi(2);
            let gamma = psychrometric_constant(params.elevation_m);
            let rn_mj_day = net_radiation_mj_m2_d(forcing, params, albedo, doy, dt_seconds);
            let alpha_pt = 1.26;
            let lambda = 2.45; // MJ / kg (mm)
            let pet_mm_day = alpha_pt * (delta / (delta + gamma)) * (rn_mj_day / lambda);
            (pet_mm_day * dt_days).max(0.0)
        }
        EtOption::PenmanMonteith => {
            let t = forcing.temp_c;
            let es_tmean = 0.6108 * (17.27 * t / (t + 237.3)).exp();
            // FAO-56 Eq. 12: daily mean saturation vapor pressure = (e°(Tmax) + e°(Tmin)) / 2;
            // FAO-56 Eq. 53: sub-daily uses instantaneous e°(T).
            let es = if dt_seconds >= 86400.0 && forcing.temp_max_c >= forcing.temp_min_c {
                let es_max =
                    0.6108 * (17.27 * forcing.temp_max_c / (forcing.temp_max_c + 237.3)).exp();
                let es_min =
                    0.6108 * (17.27 * forcing.temp_min_c / (forcing.temp_min_c + 237.3)).exp();
                0.5 * (es_max + es_min)
            } else {
                es_tmean
            };
            let ea = forcing.vapor_pressure_kpa.min(es).max(0.0);
            let vpd = (es - ea).max(0.0);
            let delta = 4098.0 * es_tmean / (t + 237.3).powi(2);
            let gamma = psychrometric_constant(params.elevation_m);
            let rn_mj_day = net_radiation_mj_m2_d(forcing, params, albedo, doy, dt_seconds);
            let u2 = forcing.wind_speed_m_s.max(0.1);

            let numerator = 0.408 * delta * rn_mj_day + gamma * (900.0 / (t + 273.15)) * u2 * vpd;
            let denominator = delta + gamma * (1.0 + 0.34 * u2);
            let pet_mm_day = (numerator / denominator).max(0.0);
            pet_mm_day * dt_days
        }
    }
}

/// Evaporate from wet canopy first, then partition remaining PET via Beer-Lambert canopy
/// extinction into bare-soil evaporation (Layer 0) and root-zone plant transpiration.
/// Returns (canopy_evap_mm, soil_evap_mm, transpiration_mm).
pub fn partition_aet(
    pet_mm: f64,
    state: &mut HruState,
    params: &HruParams,
    month_idx: usize,
    dt_seconds: f64,
) -> (f64, f64, f64) {
    if pet_mm <= 0.0 {
        return (0.0, 0.0, 0.0);
    }

    // 1. Canopy evaporation
    let canopy_evap = pet_mm.min(state.canopy_storage_mm);
    state.canopy_storage_mm -= canopy_evap;
    let pet_after_canopy = (pet_mm - canopy_evap).max(0.0);

    if pet_after_canopy <= 0.0 || state.soil_moisture_fraction.is_empty() {
        return (canopy_evap, 0.0, 0.0);
    }

    // Dynamic Beer-Lambert canopy fraction from monthly LAI
    let cur_lai = if params.monthly_lai.len() == 12 {
        params.monthly_lai[month_idx.min(11)].max(0.0)
    } else {
        2.0
    };
    let f_veg = (1.0 - (-params.canopy_k_extinction.max(0.05) * cur_lai).exp()).clamp(0.05, 0.95);

    // Partition post-canopy PET cleanly into bare soil evaporation and plant transpiration
    let pot_soil_evap = pet_after_canopy * (1.0 - f_veg);
    let pot_transpiration = pet_after_canopy * f_veg;

    // 2. Top layer bare-soil evaporation
    let top_layer_thickness_mm = params.soil_layer_thickness_m.first().copied().unwrap_or(0.1) * 1000.0;
    let top_theta = state.soil_moisture_fraction[0];
    let top_theta_res = params.soil_residual_moisture.first().copied().unwrap_or(0.05);
    let top_theta_fc = params.soil_field_capacity.first().copied().unwrap_or(0.30);

    let soil_evap_avail_mm = ((top_theta - top_theta_res).max(0.0) * top_layer_thickness_mm).max(0.0);
    let soil_evap_factor = ((top_theta - top_theta_res) / (top_theta_fc - top_theta_res).max(1e-4)).clamp(0.0, 1.0);
    let actual_soil_evap = (pot_soil_evap * soil_evap_factor).min(soil_evap_avail_mm);

    state.soil_moisture_fraction[0] -= actual_soil_evap / top_layer_thickness_mm;

    // 3. Transpiration from root zone (normalized root weights across layers)
    let num_layers = state.soil_moisture_fraction.len();
    let raw_roots: Vec<f64> = (0..num_layers)
        .map(|i| {
            params
                .root_fractions
                .get(i)
                .copied()
                .unwrap_or_else(|| 1.0 / (i + 1) as f64)
                .max(0.0)
        })
        .collect();
    let root_sum: f64 = raw_roots.iter().sum();

    let dt_days = (dt_seconds / 86400.0).max(1e-6);
    let tp_mm_d = pot_transpiration / dt_days;
    let mut actual_transpiration = 0.0;

    if root_sum > 0.0 && pot_transpiration > 0.0 {
        for i in 0..num_layers {
            let root_w = raw_roots[i] / root_sum;
            if root_w <= 0.0 {
                continue;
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
                crate::physics::wflow::feddes_water_uptake_reduction(h_cm, tp_mm_d, params)
            } else {
                ((theta - theta_wp) / (theta_fc - theta_wp).max(1e-4)).clamp(0.0, 1.0)
            };
            let avail_mm = ((theta - theta_wp).max(0.0) * thickness_mm).max(0.0);
            let layer_demand = pot_transpiration * root_w * trans_factor;
            let layer_trans = layer_demand.min(avail_mm);

            state.soil_moisture_fraction[i] -= layer_trans / thickness_mm;
            actual_transpiration += layer_trans;
        }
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

        // Seasonal check: July Hargreaves PET > January Hargreaves PET at 45°N
        let pet_jan = compute_pet(&forcing, &params, EtOption::Hargreaves, 86400.0, 0);
        let pet_jul = compute_pet(&forcing, &params, EtOption::Hargreaves, 86400.0, 6);
        assert!(pet_jul > pet_jan * 2.0, "Seasonal Ra failed: jan={pet_jan}, jul={pet_jul}");

        // Unstressed wet soil must reach full PET (no compound decay)
        let mut state = HruState {
            canopy_storage_mm: 1.0,
            soil_moisture_fraction: smallvec::smallvec![0.35, 0.35, 0.35],
            ..Default::default()
        };
        let (c_evap, s_evap, trans) = partition_aet(5.0, &mut state, &params, 6, 86400.0);
        assert!((c_evap - 1.0).abs() < 1e-12);
        assert!((c_evap + s_evap + trans - 5.0).abs() < 1e-10, "Unstressed AET should equal PET");
    }
}

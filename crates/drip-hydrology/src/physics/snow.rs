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

use crate::config::SnowOption;
use crate::types::{Forcing, HruParams, HruState};

/// Step snow accumulation, albedo aging, melt, and pore liquid retention.
/// Returns (melt_mm, sublimation_mm, ground_liquid_input_mm, glacier_melt_mm).
pub fn step_snow(
    state: &mut HruState,
    params: &HruParams,
    snow_in_mm: f64,
    rain_throughfall_mm: f64,
    forcing: &Forcing,
    option: SnowOption,
    dt_seconds: f64,
) -> (f64, f64, f64, f64) {
    if option == SnowOption::HbvSnow {
        let (melt, glacier_melt, ground_liquid) = crate::physics::wflow::step_hbv_snow_and_glacier(
            state,
            params,
            snow_in_mm,
            rain_throughfall_mm,
            forcing.temp_c,
            dt_seconds,
        );
        return (melt, 0.0, ground_liquid, glacier_melt);
    }

    // 1. Accumulate fresh snowfall (track if ground was previously snow-free)
    let was_snow_free = state.swe_mm <= 1e-9;
    state.swe_mm += snow_in_mm;

    // 2. Snow albedo dynamics
    if snow_in_mm > 0.0 && (was_snow_free || snow_in_mm >= params.albedo_refresh_snow_mm) {
        state.snow_albedo = params.snow_albedo_max;
    } else if state.swe_mm > 0.0 {
        let decay = (-params.albedo_decay_rate * (dt_seconds / 86400.0)).exp();
        state.snow_albedo = params.snow_albedo_min
            + (state.snow_albedo - params.snow_albedo_min) * decay;
    }

    if state.swe_mm <= 0.0 {
        // No snowpack exists: reset albedo to fresh snow default for next snowfall
        let ground_liquid = rain_throughfall_mm + state.snow_liquid_mm;
        state.snow_liquid_mm = 0.0;
        state.snow_temp_c = forcing.temp_c.min(0.0);
        state.snow_albedo = params.snow_albedo_max;
        return (0.0, 0.0, ground_liquid, 0.0);
    }

    let dt_days = dt_seconds / 86400.0;
    let mut melt = 0.0;
    let mut sublimation = 0.0;

    match option {
        SnowOption::TempIndex => {
            if forcing.temp_c > params.snow_t_thresh_c {
                let pot_melt = params.snow_melt_factor_mm_c_d
                    * (forcing.temp_c - params.snow_t_thresh_c)
                    * dt_days;
                melt = pot_melt.min(state.swe_mm);
            }
        }
        SnowOption::TempIndexRad => {
            let temp_excess = (forcing.temp_c - params.snow_t_thresh_c).max(0.0);
            let net_sw = forcing.solar_rad_w_m2 * (1.0 - state.snow_albedo);
            let pot_melt = (params.snow_melt_factor_mm_c_d * temp_excess
                + params.snow_melt_factor_rad * net_sw)
                * dt_days;
            melt = pot_melt.clamp(0.0, state.swe_mm);
        }
        SnowOption::EnergyBalance2Layer => {
            // Bulk snowpack energy balance (net shortwave + longwave + sensible + latent + cold content)
            let sigma = 5.670374e-8;
            let t_air_k = forcing.temp_c + 273.15;
            let t_snow_c = state.snow_temp_c.min(0.0);
            let t_snow_k = t_snow_c + 273.15;

            // Incoming longwave radiation via Brutsaert formula
            let ea = forcing.vapor_pressure_kpa.max(0.01);
            let emissivity_air = (1.24 * (ea * 10.0 / t_air_k).powf(1.0 / 7.0)).clamp(0.4, 1.0);
            let lw_in = emissivity_air * sigma * t_air_k.powi(4);
            let lw_out = 0.98 * sigma * t_snow_k.powi(4);
            let sw_net = forcing.solar_rad_w_m2 * (1.0 - state.snow_albedo);
            let net_rad = sw_net + lw_in - lw_out;

            // Turbulent sensible & latent heat flux (bulk aerodynamic transfer)
            let rho_air = 1.225; // kg/m³
            let cp_air = 1005.0; // J/(kg K)
            let c_h = 0.002; // bulk transfer coefficient
            let wind = forcing.wind_speed_m_s.max(0.0);
            let sensible_flux = rho_air * cp_air * c_h * wind * (forcing.temp_c - t_snow_c);

            // Saturation vapor pressure over ice (kPa) and latent heat flux (W/m²)
            let es_snow = 0.61078 * (21.875 * t_snow_c / (t_snow_c + 265.5)).exp();
            let p_atm_kpa = 101.3 * ((293.0 - 0.0065 * params.elevation_m.clamp(-500.0, 9000.0)) / 293.0).powf(5.26);
            let lambda_s = 2_834_000.0; // J/kg latent heat of sublimation
            let latent_flux = rho_air * lambda_s * c_h * wind * (0.622 / p_atm_kpa) * (ea - es_snow);

            // Physical sublimation mass loss when vapor gradient drives snow -> air transfer
            if latent_flux < 0.0 && state.swe_mm > 0.0 {
                let pot_sub = (-latent_flux * dt_seconds) / lambda_s;
                sublimation = pot_sub.clamp(0.0, state.swe_mm);
            }

            // Latent heat of fusion J/kg; specific heat of ice J/(kg K)
            let lambda_f = 334_000.0;
            let c_ice = 2100.0;
            let swe_avail = (state.swe_mm - sublimation).max(0.0);
            let total_flux_w_m2 = net_rad + sensible_flux + latent_flux;

            if swe_avail > 0.0 {
                let energy_j_m2 = total_flux_w_m2 * dt_seconds;
                let heat_cap = c_ice * swe_avail;
                let cold_content_j = heat_cap * (-t_snow_c).max(0.0);

                if energy_j_m2 > cold_content_j {
                    // Cold content satisfied; remaining positive energy melts the snowpack
                    state.snow_temp_c = 0.0;
                    let melt_energy = energy_j_m2 - cold_content_j;
                    melt = (melt_energy / lambda_f).clamp(0.0, swe_avail);
                } else {
                    // Pack warms below freezing or cools further without melting
                    let d_temp = energy_j_m2 / heat_cap;
                    state.snow_temp_c = (t_snow_c + d_temp).clamp(-30.0, 0.0);
                }
            }
        }
        SnowOption::HbvSnow => unreachable!(),
    }

    state.swe_mm -= melt + sublimation;

    // 3. Liquid water routing through snowpack (refreezing & liquid storage capacity)
    // Snow can hold ~5% of SWE in liquid pore water
    let max_liquid_capacity = 0.05 * state.swe_mm;
    let available_liquid = state.snow_liquid_mm + rain_throughfall_mm + melt;

    let (final_liquid, ground_liquid_input) = if state.snow_temp_c < 0.0 && available_liquid > 0.0 {
        // Refreeze liquid water: cold content releases latent heat to warm the pack
        let cold_content_j = 2100.0 * state.swe_mm * (-state.snow_temp_c);
        let max_refreeze_mm = cold_content_j / 334_000.0;
        let refrozen = available_liquid.min(max_refreeze_mm);
        state.swe_mm += refrozen;
        if state.swe_mm > 0.0 && refrozen > 0.0 {
            let released_j = refrozen * 334_000.0;
            let new_heat_cap = 2100.0 * state.swe_mm;
            state.snow_temp_c = (state.snow_temp_c + released_j / new_heat_cap).min(0.0);
        }
        let max_liquid_post = 0.05 * state.swe_mm;
        let liquid_remaining = available_liquid - refrozen;

        if liquid_remaining > max_liquid_post {
            (max_liquid_post, liquid_remaining - max_liquid_post)
        } else {
            (liquid_remaining, 0.0)
        }
    } else if available_liquid > max_liquid_capacity {
        (max_liquid_capacity, available_liquid - max_liquid_capacity)
    } else {
        (available_liquid, 0.0)
    };

    state.snow_liquid_mm = final_liquid;

    (melt, sublimation, ground_liquid_input, 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_snow_mass_conservation() {
        let params = HruParams::default();
        let forcing = Forcing {
            temp_c: 5.0,
            solar_rad_w_m2: 300.0,
            wind_speed_m_s: 3.0,
            ..Default::default()
        };

        for opt in [
            SnowOption::TempIndex,
            SnowOption::TempIndexRad,
            SnowOption::EnergyBalance2Layer,
            SnowOption::HbvSnow,
        ] {
            let mut state = HruState {
                swe_mm: 50.0,
                snow_liquid_mm: 2.0,
                ..Default::default()
            };
            let initial_total_water = state.swe_mm + state.snow_liquid_mm;
            let snow_in = 0.0;
            let rain_in = 10.0;

            let (melt, sub, ground_liquid, _glac) =
                step_snow(&mut state, &params, snow_in, rain_in, &forcing, opt, 86400.0);

            let final_total_water = state.swe_mm + state.snow_liquid_mm + ground_liquid + sub;
            let diff = (initial_total_water + snow_in + rain_in) - final_total_water;
            assert!(
                diff.abs() < 1e-10,
                "Snow mass conservation failed for {opt:?}: diff={diff}, melt={melt}"
            );
        }
    }
}

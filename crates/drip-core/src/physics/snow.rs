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

    // 1. Accumulate fresh snowfall
    state.swe_mm += snow_in_mm;

    // 2. Snow albedo dynamics
    if snow_in_mm > params.albedo_refresh_snow_mm {
        state.snow_albedo = params.snow_albedo_max;
    } else {
        let decay = (-params.albedo_decay_rate * (dt_seconds / 86400.0)).exp();
        state.snow_albedo = params.snow_albedo_min
            + (state.snow_albedo - params.snow_albedo_min) * decay;
    }

    if state.swe_mm <= 0.0 {
        // No snowpack exists
        let ground_liquid = rain_throughfall_mm + state.snow_liquid_mm;
        state.snow_liquid_mm = 0.0;
        state.snow_temp_c = forcing.temp_c.min(0.0);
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
            // Stefan-Boltzmann constant W/(m² K⁴)
            let sigma = 5.670374e-8;
            let t_air_k = forcing.temp_c + 273.15;
            let t_snow_k = (state.snow_temp_c + 273.15).min(273.15);

            // Incoming longwave radiation via Brutsaert formula
            let ea = forcing.vapor_pressure_kpa;
            let emissivity_air = (1.24 * (ea * 10.0 / t_air_k).powf(1.0 / 7.0)).min(1.0);
            let lw_in = emissivity_air * sigma * t_air_k.powi(4);
            let lw_out = 0.98 * sigma * t_snow_k.powi(4);
            let sw_net = forcing.solar_rad_w_m2 * (1.0 - state.snow_albedo);
            let net_rad = sw_net + lw_in - lw_out;

            // Turbulent sensible & latent heat flux approximation
            let rho_air = 1.225; // kg/m³
            let cp_air = 1005.0; // J/(kg K)
            let c_h = 0.002; // bulk transfer coefficient
            let sensible_flux = rho_air * cp_air * c_h * forcing.wind_speed_m_s * (forcing.temp_c - state.snow_temp_c);

            // Latent heat of fusion J/kg
            let lambda_f = 334_000.0;

            let total_flux_w_m2 = net_rad + sensible_flux;

            if total_flux_w_m2 > 0.0 && forcing.temp_c > 0.0 {
                // Energy produces melt (1 mm of water = 1 kg/m² -> lambda_f Joules)
                let energy_j_m2 = total_flux_w_m2 * dt_seconds;
                let pot_melt = energy_j_m2 / lambda_f;
                melt = pot_melt.clamp(0.0, state.swe_mm);
                state.snow_temp_c = 0.0;
            } else {
                // Pack cools or warms below freezing
                let snow_heat_capacity = 2100.0 * state.swe_mm; // J/(K m²)
                if snow_heat_capacity > 0.0 {
                    let d_temp = (total_flux_w_m2 * dt_seconds) / snow_heat_capacity;
                    state.snow_temp_c = (state.snow_temp_c + d_temp).min(0.0).max(-30.0);
                }
                // Minor dry sublimation
                if forcing.wind_speed_m_s > 0.5 && state.swe_mm > 0.0 {
                    sublimation = (0.1 * dt_days).min(state.swe_mm * 0.01);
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
        let liquid_remaining = available_liquid - refrozen;

        if liquid_remaining > max_liquid_capacity {
            (max_liquid_capacity, liquid_remaining - max_liquid_capacity)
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

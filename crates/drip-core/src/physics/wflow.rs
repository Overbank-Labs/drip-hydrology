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

use crate::types::{AquiferParams, AquiferState, HruParams, HruState, SoilVec};
use smallvec::smallvec;

/// Step Gash (1979) analytical rainfall interception.
/// Calculates canopy storage capacity from LAI if provided:
/// S_leaf_max = S_leaf * LAI, S_canopy_max = S_leaf_max + S_wood_max.
/// Gap fraction p = exp(-k * LAI).
/// Conserves mass strictly: initial_storage + rain_mm == new_storage + throughfall.
pub fn step_gash_canopy(
    current_storage_mm: f64,
    rain_mm: f64,
    params: &HruParams,
    month_idx: usize,
) -> (f64, f64) {
    if rain_mm <= 0.0 && current_storage_mm <= 0.0 {
        return (0.0, 0.0);
    }

    let cur_lai = if params.monthly_lai.len() == 12 {
        params.monthly_lai[month_idx.min(11)].max(0.0)
    } else {
        2.0
    };

    let s_canopy = if cur_lai > 0.0 && params.specific_leaf_storage_mm > 0.0 {
        params.specific_leaf_storage_mm * cur_lai + params.storage_wood_mm
    } else {
        params.canopy_max_storage_mm.max(0.1)
    };

    let p = if cur_lai > 0.0 && params.canopy_k_extinction > 0.0 {
        (-params.canopy_k_extinction * cur_lai).exp().clamp(0.01, 0.99)
    } else {
        params.canopy_gap_fraction.clamp(0.01, 0.99)
    };

    let p_t = params.stemflow_fraction.clamp(0.0, 0.2);
    let r_bar = params.gash_r_bar_mm_h.max(0.05);
    let e_w_bar = params.gash_evap_wet_mm_h.max(0.01);

    // Rainfall needed to saturate canopy P'
    let denom = (1.0 - p - p_t).max(0.05);
    let ratio = (e_w_bar / r_bar) / denom;
    let p_prime = if ratio < 0.999 {
        -(r_bar * s_canopy / e_w_bar) * (1.0 - ratio).ln()
    } else {
        s_canopy / denom
    };
    let p_prime = p_prime.max(0.0);

    // Interception loss during event
    let interception_loss = if rain_mm < p_prime {
        (denom * rain_mm).min(rain_mm)
    } else {
        let i_wet = denom * p_prime;
        let i_evap = (e_w_bar / r_bar) * (rain_mm - p_prime);
        (i_wet + i_evap).clamp(0.0, rain_mm)
    };

    let direct_throughfall = (rain_mm - interception_loss).max(0.0);
    let intercepted = rain_mm - direct_throughfall;

    let mut new_storage = current_storage_mm + intercepted;
    let overflow = if new_storage > s_canopy {
        let ex = new_storage - s_canopy;
        new_storage = s_canopy;
        ex
    } else {
        0.0
    };

    (new_storage, direct_throughfall + overflow)
}

/// Step modified Rutter model for sub-daily timesteps without drainage.
/// Stemflow fraction is fixed to 0.1 * canopy gap fraction.
/// Conserves mass strictly.
pub fn step_modified_rutter_canopy(
    current_storage_mm: f64,
    rain_mm: f64,
    params: &HruParams,
    month_idx: usize,
) -> (f64, f64) {
    if rain_mm <= 0.0 && current_storage_mm <= 0.0 {
        return (0.0, 0.0);
    }

    let cur_lai = if params.monthly_lai.len() == 12 {
        params.monthly_lai[month_idx.min(11)].max(0.0)
    } else {
        2.0
    };

    let s_canopy = if cur_lai > 0.0 && params.specific_leaf_storage_mm > 0.0 {
        params.specific_leaf_storage_mm * cur_lai + params.storage_wood_mm
    } else {
        params.canopy_max_storage_mm.max(0.1)
    };

    let p = if cur_lai > 0.0 && params.canopy_k_extinction > 0.0 {
        (-params.canopy_k_extinction * cur_lai).exp().clamp(0.01, 0.99)
    } else {
        params.canopy_gap_fraction.clamp(0.01, 0.99)
    };

    let stemflow_frac = (0.1 * p).min(1.0 - p);
    let stemflow = rain_mm * stemflow_frac;
    let direct_throughfall = rain_mm * p;
    let intercepted = rain_mm * (1.0 - p - stemflow_frac);

    let mut storage = current_storage_mm + intercepted;
    let excess = if storage > s_canopy {
        let ex = storage - s_canopy;
        storage = s_canopy;
        ex
    } else {
        0.0
    };

    (storage, direct_throughfall + stemflow + excess)
}

/// Step Wflow HBV-96 snowpack and HBV-light glacier dynamics.
/// Snowpack includes dry snow store and liquid water store.
/// Refreezing rate is controlled by s_ddf and s_refreeze (0.05).
/// Water holding capacity s_whc (0.10) limits liquid water before snow runoff.
/// Glacier conversion turns snow into ice, and melts glacier when snow < 10 mm.
/// Conserves mass strictly: initial snow+glacier + inputs == final snow+glacier + ground_liquid.
pub fn step_hbv_snow_and_glacier(
    state: &mut HruState,
    params: &HruParams,
    snow_in_mm: f64,
    rain_throughfall_mm: f64,
    temp_c: f64,
    dt_seconds: f64,
) -> (f64, f64, f64) {
    let dt_days = dt_seconds / 86400.0;

    // 1. Accumulate fresh snowfall to dry snowpack
    state.swe_mm += snow_in_mm;

    // 2. Glacier snow-to-ice conversion (HBV-light)
    let f_glac = params.glacier_fraction.clamp(0.0, 1.0);
    if f_glac > 0.0 && state.swe_mm > 0.0 {
        let max_rate = 8.0 * dt_days;
        let conv_rate = (params.glacier_snow_to_ice_rate * state.swe_mm).min(max_rate);
        let conv_swe = conv_rate * f_glac;
        let actual_conv = conv_swe.min(state.swe_mm);
        state.swe_mm -= actual_conv;
        if f_glac > 0.0 {
            state.glacier_store_mm += actual_conv / f_glac;
        }
    }

    // 3. Liquid precipitation adds to snowpack liquid water store
    state.snow_liquid_mm += rain_throughfall_mm;

    // 4. Snowmelt / Refreezing
    let mut melt = 0.0;
    if temp_c > params.snow_t_thresh_c {
        let pot_melt = params.snow_melt_factor_mm_c_d * (temp_c - params.snow_t_thresh_c) * dt_days;
        melt = pot_melt.min(state.swe_mm);
        state.swe_mm -= melt;
        state.snow_liquid_mm += melt;
    } else {
        let pot_refreeze = params.snow_melt_factor_mm_c_d
            * params.snow_refreeze_factor
            * (params.snow_t_thresh_c - temp_c)
            * dt_days;
        let refreeze = pot_refreeze.min(state.snow_liquid_mm);
        state.snow_liquid_mm -= refreeze;
        state.swe_mm += refreeze;
    }

    // 5. Water holding capacity (s_whc)
    let max_liquid = params.snow_whc.max(0.0) * state.swe_mm;
    let snow_runoff = if state.snow_liquid_mm > max_liquid {
        let excess = state.snow_liquid_mm - max_liquid;
        state.snow_liquid_mm = max_liquid;
        excess
    } else {
        0.0
    };

    // 6. Glacier melt (enabled when snow on glacier < 10 mm)
    let mut glacier_melt = 0.0;
    if f_glac > 0.0 && state.swe_mm < 10.0 && state.glacier_store_mm > 0.0 {
        if temp_c > params.glacier_melt_t_thresh_c {
            let pot_glac_melt = params.glacier_melt_factor_mm_c_d
                * (temp_c - params.glacier_melt_t_thresh_c)
                * dt_days;
            let act_melt = pot_glac_melt.min(state.glacier_store_mm);
            state.glacier_store_mm -= act_melt;
            glacier_melt = act_melt * f_glac;
        }
    }

    let ground_liquid = snow_runoff + glacier_melt;
    (melt, glacier_melt, ground_liquid)
}

/// Compute Feddes root water uptake reduction factor alpha in [0, 1] as a function of soil water pressure head h (cm).
/// h3 is dynamically calculated from potential transpiration rate Tp (mm/day) between 1 and 5 mm/day.
pub fn feddes_water_uptake_reduction(h_cm: f64, tp_mm_d: f64, params: &HruParams) -> f64 {
    let h_abs = h_cm.abs();
    let h1_abs = params.feddes_h1_cm.abs();
    let h2_abs = params.feddes_h2_cm.abs();
    let h4_abs = params.feddes_h4_cm.abs();

    // Interpolate h3 based on Tp between 1 mm/d (h3_low, more negative) and 5 mm/d (h3_high, less negative)
    let tp_clamped = tp_mm_d.clamp(1.0, 5.0);
    let frac = (tp_clamped - 1.0) / 4.0;
    let h3_abs = params.feddes_h3_low_cm.abs()
        + (params.feddes_h3_high_cm.abs() - params.feddes_h3_low_cm.abs()) * frac;

    if h_abs >= h4_abs {
        // Below wilting point: complete drought stress
        0.0
    } else if h_abs > h3_abs {
        // Linear drought stress reduction between h3 and h4
        ((h4_abs - h_abs) / (h4_abs - h3_abs).max(1.0)).clamp(0.0, 1.0)
    } else if h_abs >= h2_abs {
        // Optimal moisture conditions (between field capacity and h3)
        1.0
    } else if h_abs >= h1_abs {
        // Between field capacity and anoxic threshold
        let a1 = params.feddes_alpha_h1.clamp(0.0, 1.0);
        (a1 + (1.0 - a1) * ((h_abs - h1_abs) / (h2_abs - h1_abs).max(1.0))).clamp(0.0, 1.0)
    } else {
        // Very wet / oxygen deficit
        params.feddes_alpha_h1.clamp(0.0, 1.0)
    }
}

/// Pressure head h (cm) from volumetric soil moisture theta using Brooks-Corey retention:
/// (theta - theta_r) / (theta_s - theta_r) = (h_b / h)^lambda
pub fn brooks_corey_pressure_head(
    theta: f64,
    theta_s: f64,
    theta_r: f64,
    lambda: f64,
    h_b_cm: f64,
) -> f64 {
    let se = ((theta - theta_r) / (theta_s - theta_r).max(1e-4)).clamp(0.001, 1.0);
    let lam = lambda.max(0.01);
    -(h_b_cm.max(1.0) / se.powf(1.0 / lam))
}

/// Infiltration capacity reduction factor f_frozen for frozen soils (Wigmosta et al. 2009).
pub fn frozen_soil_reduction(soil_temp_c: f64, f_red_frozen: f64) -> f64 {
    let f_red = f_red_frozen.clamp(0.001, 0.999);
    let b = 1.0 / (1.0 - f_red);
    let t_clamped = soil_temp_c.clamp(-50.0, 50.0);
    let s_curve = 1.0 / (b + (-8.0 * t_clamped).exp());
    (s_curve + f_red).clamp(0.01, 1.0)
}

/// SBM Infiltration with compacted/non-compacted areas and frozen soil reduction.
/// Conserves mass strictly: surface_runoff + infiltrated == liquid_input.
pub fn step_wflow_infiltration(
    liquid_input_mm: f64,
    state: &mut HruState,
    params: &HruParams,
    dt_seconds: f64,
) -> (f64, f64) {
    if liquid_input_mm <= 0.0 {
        return (0.0, 0.0);
    }

    // 1. Frozen soil reduction
    let f_frozen = if params.soil_infiltration_reduction_flag {
        frozen_soil_reduction(state.soil_temp_c, params.f_red_frozen)
    } else {
        1.0
    };

    // 2. Base infiltration capacity from surface Ksat
    let kv0_mm_s = params.soil_ksat_m_s.first().copied().unwrap_or(1e-5) * 1000.0;
    let cap_noncompact_mm = (kv0_mm_s * dt_seconds * f_frozen).max(0.1);
    let cap_compact_mm = cap_noncompact_mm * params.compacted_infil_factor.clamp(0.01, 1.0);

    // Split input into compacted and non-compacted areas
    let f_comp = params.compacted_fraction.clamp(0.0, 0.99);
    let p_comp = liquid_input_mm * f_comp;
    let p_noncomp = liquid_input_mm * (1.0 - f_comp);

    let runoff_comp = (p_comp - cap_compact_mm).max(0.0);
    let infil_comp = p_comp - runoff_comp;

    let runoff_noncomp = (p_noncomp - cap_noncompact_mm).max(0.0);
    let infil_noncomp = p_noncomp - runoff_noncomp;

    let hortonian_runoff = runoff_comp + runoff_noncomp;
    let mut infiltrated = infil_comp + infil_noncomp;

    // 3. Saturation excess check against available pore space
    let mut total_unsat_deficit_mm = 0.0;
    for (i, &thick_m) in params.soil_layer_thickness_m.iter().enumerate() {
        let phi = params.soil_porosity.get(i).copied().unwrap_or(0.40);
        let theta = state.soil_moisture_fraction.get(i).copied().unwrap_or(0.20);
        let layer_thick_mm = thick_m * 1000.0;
        total_unsat_deficit_mm += (phi - theta).max(0.0) * layer_thick_mm;
    }

    if infiltrated > total_unsat_deficit_mm {
        let saturation_excess = infiltrated - total_unsat_deficit_mm;
        infiltrated = total_unsat_deficit_mm;
        (hortonian_runoff + saturation_excess, infiltrated)
    } else {
        (hortonian_runoff, infiltrated)
    }
}

/// SBM multi-layer unsaturated percolation with Brooks-Corey conductivity and Ksat depth profile.
/// Returns (percolation_per_layer, deep_recharge_mm).
/// Conserves mass strictly.
pub fn step_wflow_percolation(
    infiltrated_mm: f64,
    state: &mut HruState,
    params: &HruParams,
    dt_seconds: f64,
) -> (SoilVec, f64) {
    let num_layers = state.soil_moisture_fraction.len();
    if num_layers == 0 {
        return (SoilVec::new(), infiltrated_mm);
    }

    let mut percolation_fluxes = smallvec![0.0; num_layers];
    let mut inflow_mm = infiltrated_mm;
    let kv0_mm_s = params.soil_ksat_m_s.first().copied().unwrap_or(1e-5) * 1000.0;
    let f_kv = params.f_kv_decay_m.max(0.01);

    let mut cum_depth_m = 0.0;

    for i in 0..num_layers {
        let thick_m = params.soil_layer_thickness_m.get(i).copied().unwrap_or(0.3);
        cum_depth_m += thick_m;
        let thick_mm = thick_m * 1000.0;
        let phi = params.soil_porosity.get(i).copied().unwrap_or(0.40);
        let theta_res = params.soil_residual_moisture.get(i).copied().unwrap_or(0.05);
        let theta_fc = params.soil_field_capacity.get(i).copied().unwrap_or(0.28);
        let lambda = params.soil_brooks_corey_lambda.get(i).copied().unwrap_or(0.25).max(0.01);

        // Ksat at bottom of layer with exponential-constant profile
        let z_eval = cum_depth_m.min(params.z_exp_m);
        let ksat_layer_mm_s = kv0_mm_s * (-f_kv * z_eval).exp();

        let mut current_water_mm = state.soil_moisture_fraction[i] * thick_mm + inflow_mm;
        let max_water_mm = phi * thick_mm;
        let fc_water_mm = theta_fc * thick_mm;

        // Sub-step nonlinear Brooks-Corey drainage (max 1-hour sub-steps)
        let n_sub = (dt_seconds / 3600.0).ceil().clamp(1.0, 24.0) as usize;
        let sub_dt = dt_seconds / n_sub as f64;
        let c_n = (2.0 + 3.0 * lambda) / lambda;
        let mut drain_mm = 0.0;
        for _ in 0..n_sub {
            let drainable_mm = (current_water_mm - fc_water_mm).max(0.0);
            if drainable_mm <= 1e-12 {
                break;
            }
            let se = ((current_water_mm / thick_mm - theta_res) / (phi - theta_res).max(1e-4)).clamp(0.0, 1.0);
            let pot_flux_mm = ksat_layer_mm_s * se.powf(c_n) * sub_dt;
            let step_drain = pot_flux_mm.clamp(0.0, drainable_mm);
            current_water_mm -= step_drain;
            drain_mm += step_drain;
        }

        // Overflow if layer exceeds porosity
        let overflow = if current_water_mm > max_water_mm {
            let ex = current_water_mm - max_water_mm;
            current_water_mm = max_water_mm;
            ex
        } else {
            0.0
        };

        percolation_fluxes[i] = drain_mm + overflow;
        state.soil_moisture_fraction[i] = (current_water_mm / thick_mm).clamp(0.0, phi);
        inflow_mm = percolation_fluxes[i];
    }

    let deep_recharge_mm = percolation_fluxes.last().copied().unwrap_or(0.0);
    (percolation_fluxes, deep_recharge_mm)
}

/// SBM saturated zone water balance: capillary rise, leakage, and water table tracking.
/// Conserves mass strictly: storage_init + recharge == storage_final + baseflow + capillary_rise + leakage.
pub fn step_wflow_groundwater(
    state: &mut AquiferState,
    hru_state: &mut HruState,
    params: &AquiferParams,
    hru_params: &HruParams,
    recharge_mm: f64,
    dt_seconds: f64,
) -> (f64, f64, f64) {
    let dt_days = dt_seconds / 86400.0;
    state.storage_mm += recharge_mm;

    // Soil column depth in meters
    let z_soil_m: f64 = hru_params.soil_layer_thickness_m.iter().sum::<f64>().max(0.5);
    let mean_porosity = if !hru_params.soil_porosity.is_empty() {
        hru_params.soil_porosity.iter().sum::<f64>() / hru_params.soil_porosity.len() as f64
    } else {
        0.40
    };
    let mean_res = if !hru_params.soil_residual_moisture.is_empty() {
        hru_params.soil_residual_moisture.iter().sum::<f64>() / hru_params.soil_residual_moisture.len() as f64
    } else {
        0.05
    };
    let theta_eff = (mean_porosity - mean_res).max(0.10);

    // Water table depth below surface
    let z_watertable_m = (z_soil_m - (state.storage_mm * 1e-3) / theta_eff).clamp(0.0, z_soil_m);
    hru_state.water_table_depth_m = z_watertable_m;
    hru_state.sbm_saturated_store_mm = state.storage_mm;

    // 1. Capillary rise into unsaturated bottom layer
    let mut capillary_rise_mm = 0.0;
    let rooting_depth_m = 0.5; // typical root depth
    let cap_max_depth = hru_params.capillary_max_depth_m.max(0.5);

    if z_watertable_m > rooting_depth_m && z_watertable_m < cap_max_depth && state.storage_mm > 0.0 {
        let depth_ratio = 1.0 - z_watertable_m / cap_max_depth;
        let c_scale = depth_ratio.powf(hru_params.capillary_n.max(1.0));
        let kv0_mm_d = hru_params.soil_ksat_m_s.first().copied().unwrap_or(1e-5) * 86_400_000.0;
        let c_max = (kv0_mm_d * dt_days).min(state.storage_mm);
        let pot_rise = c_max * c_scale;

        // Limit by available pore space in bottom soil layer (volume-conserving across differing areas)
        if let Some(&last_thick_m) = hru_params.soil_layer_thickness_m.last() {
            if !hru_state.soil_moisture_fraction.is_empty() && last_thick_m > 0.0 {
                let last_idx = hru_state.soil_moisture_fraction.len() - 1;
                let phi = hru_params.soil_porosity.get(last_idx).copied().unwrap_or(0.40);
                let cur_theta = hru_state.soil_moisture_fraction[last_idx];
                let aq_area = params.area_m2.max(1.0);
                let hru_area = hru_params.area_m2.max(1.0);
                let avail_soil_m3 = (phi - cur_theta).max(0.0) * last_thick_m * hru_area;
                let pot_rise_m3 = pot_rise * 1e-3 * aq_area;
                let avail_aq_m3 = state.storage_mm * 1e-3 * aq_area;
                let act_vol_m3 = pot_rise_m3.min(avail_soil_m3).min(avail_aq_m3);

                let act_rise_aq_mm = (act_vol_m3 / aq_area) * 1000.0;
                state.storage_mm -= act_rise_aq_mm;
                hru_state.soil_moisture_fraction[last_idx] += act_vol_m3 / (last_thick_m * hru_area);
                capillary_rise_mm = act_rise_aq_mm;
            }
        }
    }

    // 2. Saturated zone leakage
    let mut leakage_mm = 0.0;
    if hru_params.max_leakage_mm_d > 0.0 && state.storage_mm > 0.0 {
        let pot_leakage = hru_params.max_leakage_mm_d * dt_days;
        leakage_mm = pot_leakage.min(state.storage_mm);
        state.storage_mm -= leakage_mm;
    }

    // 3. Topog_SBM lateral kinematic wave baseflow discharge
    // q_lat = (K_v0 * S0 / f_Kv) * (1 - exp(-f_Kv * z_sat)) [m²/d], divided by flow_length_m -> mm/d
    let f_kv = hru_params.f_kv_decay_m.max(0.01);
    let slope = hru_params.slope.max(0.001);
    let flow_len_m = hru_params.flow_length_m.max(1.0);
    let kv0_m_d = hru_params.soil_ksat_m_s.first().copied().unwrap_or(1e-5) * 86400.0;
    let sat_depth_m = (z_soil_m - z_watertable_m).max(0.0);
    let pot_baseflow_mm = ((kv0_m_d * slope / (f_kv * flow_len_m))
        * (1.0 - (-f_kv * sat_depth_m).exp())
        * 1000.0
        * dt_days)
        .max(0.0);
    let baseflow_mm = pot_baseflow_mm.min(state.storage_mm);
    state.storage_mm -= baseflow_mm;

    // Update water table depth and groundwater head consistently after outflows
    let final_wt_depth = (z_soil_m - (state.storage_mm * 1e-3) / theta_eff).clamp(0.0, z_soil_m);
    hru_state.water_table_depth_m = final_wt_depth;
    hru_state.sbm_saturated_store_mm = state.storage_mm;
    state.head_m = params.ground_elevation_m - final_wt_depth;

    (baseflow_mm, capillary_rise_mm, leakage_mm)
}

/// Step water demand, non-paddy & paddy irrigation, and return flow fractions.
/// Returns (irrigation_applied_mm, soil_irrigation_mm, non_irrig_gross_mm, non_irrig_return_frac, paddy_runoff_mm, paddy_evap_mm).
/// Non-irrigation demand is abstracted from basin groundwater/surface storage in the engine loop,
/// with consumptive loss booked to `diversion_outflow_m3` and return flow routed to reaches.
/// Conserves paddy mass strictly: init_paddy + irrigation_applied == final_paddy + soil_irrigation + paddy_runoff + paddy_evap.
pub fn step_water_demand_and_irrigation(
    state: &mut HruState,
    params: &HruParams,
    pet_mm: f64,
    dt_seconds: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    let dt_days = dt_seconds / 86400.0;
    let mut irrigation_applied = 0.0;
    let mut soil_irrigation = 0.0;
    let mut paddy_runoff = 0.0;
    let mut paddy_evap = 0.0;

    // 1. Non-irrigation demand (abstracted from basin storage in engine.rs)
    let gross_nonirrig = (params.non_irrigation_gross_demand_mm_d * dt_days).max(0.0);
    let net_nonirrig = (params.non_irrigation_net_demand_mm_d * dt_days).clamp(0.0, gross_nonirrig);
    let non_irrig_ret_frac = if gross_nonirrig > 0.0 {
        (1.0 - net_nonirrig / gross_nonirrig).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // 2. Non-paddy irrigation (triggered when root zone depleted below field capacity)
    if params.irrigation_trigger && params.paddy_h_opt_mm <= 0.0 {
        let mut deficit_mm = 0.0;
        for (i, &thick_m) in params.soil_layer_thickness_m.iter().enumerate() {
            let fc = params.soil_field_capacity.get(i).copied().unwrap_or(0.28);
            let cur = state.soil_moisture_fraction.get(i).copied().unwrap_or(0.20);
            if cur < fc {
                deficit_mm += (fc - cur) * thick_m * 1000.0;
            }
        }
        if deficit_mm > 0.0 {
            let eff = params.irrigation_efficiency.clamp(0.1, 1.0);
            let max_irrig = params.irrigation_max_rate_mm_d * dt_days;
            let gross_req = (deficit_mm / eff).min(max_irrig);
            irrigation_applied += gross_req;
            soil_irrigation += gross_req;
        }
    }

    // 3. Paddy irrigation & ponding
    if params.irrigation_trigger && params.paddy_h_opt_mm > 0.0 {
        paddy_evap = (pet_mm * 0.5).clamp(0.0, state.paddy_depth_mm);
        state.paddy_depth_mm -= paddy_evap;

        if state.paddy_depth_mm < params.paddy_h_min_mm {
            let eff = params.irrigation_efficiency.clamp(0.1, 1.0);
            let deficit = (params.paddy_h_opt_mm - state.paddy_depth_mm).max(0.0);
            let max_irrig = params.irrigation_max_rate_mm_d * dt_days;
            let gross_req = (deficit / eff).min(max_irrig);
            state.paddy_depth_mm += gross_req * eff;
            soil_irrigation += gross_req * (1.0 - eff);
            irrigation_applied += gross_req;
        }

        if state.paddy_depth_mm > params.paddy_h_max_mm {
            paddy_runoff = state.paddy_depth_mm - params.paddy_h_max_mm;
            state.paddy_depth_mm = params.paddy_h_max_mm;
        }
    }

    (
        irrigation_applied,
        soil_irrigation,
        gross_nonirrig,
        non_irrig_ret_frac,
        paddy_runoff,
        paddy_evap,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gash_canopy_conservation() {
        let params = HruParams::default();
        let rain = 25.0;
        let init_s = 0.5;
        let (new_s, throughfall) = step_gash_canopy(init_s, rain, &params, 5);
        let diff = (init_s + rain) - (new_s + throughfall);
        assert!(diff.abs() < 1e-12, "Gash mass imbalance: {diff}");
        assert!(throughfall > 0.0);
        assert!(new_s <= params.canopy_max_storage_mm);
    }

    #[test]
    fn test_modified_rutter_conservation() {
        let params = HruParams::default();
        let rain = 15.0;
        let init_s = 0.2;
        let (new_s, throughfall) = step_modified_rutter_canopy(init_s, rain, &params, 5);
        let diff = (init_s + rain) - (new_s + throughfall);
        assert!(diff.abs() < 1e-12, "Modified Rutter mass imbalance: {diff}");
    }

    #[test]
    fn test_hbv_snow_and_glacier_conservation() {
        let mut state = HruState {
            swe_mm: 50.0,
            snow_liquid_mm: 2.0,
            glacier_store_mm: 1000.0,
            ..Default::default()
        };
        let mut params = HruParams::default();
        params.glacier_fraction = 0.20;

        let snow_in = 10.0;
        let rain_in = 5.0;
        let init_total = state.swe_mm + state.snow_liquid_mm + state.glacier_store_mm * params.glacier_fraction;

        let (_melt, _glac_melt, ground_liquid) =
            step_hbv_snow_and_glacier(&mut state, &params, snow_in, rain_in, 5.0, 86400.0);

        let final_total = state.swe_mm + state.snow_liquid_mm + state.glacier_store_mm * params.glacier_fraction + ground_liquid;
        let diff = (init_total + snow_in + rain_in) - final_total;
        assert!(diff.abs() < 1e-10, "Snow/glacier mass imbalance: {diff}");
    }

    #[test]
    fn test_feddes_reduction() {
        let params = HruParams::default();
        // At field capacity h = -100 cm: alpha should be 1.0
        let a_fc = feddes_water_uptake_reduction(-100.0, 3.0, &params);
        assert_eq!(a_fc, 1.0);

        // Beyond wilting point h = -20000 cm: alpha should be 0.0
        let a_wp = feddes_water_uptake_reduction(-20000.0, 3.0, &params);
        assert_eq!(a_wp, 0.0);

        // Between h3 and h4: alpha in (0, 1)
        let a_mid = feddes_water_uptake_reduction(-5000.0, 3.0, &params);
        assert!(a_mid > 0.0 && a_mid < 1.0);

        // At h = -600 cm: unstressed at low demand (Tp=1 -> h3=-800), stressed at high demand (Tp=5 -> h3=-400)
        let a_low_tp = feddes_water_uptake_reduction(-600.0, 1.0, &params);
        let a_high_tp = feddes_water_uptake_reduction(-600.0, 5.0, &params);
        assert_eq!(a_low_tp, 1.0);
        assert!(a_high_tp < 1.0 && a_high_tp > 0.9);
    }

    #[test]
    fn test_wflow_infiltration_and_percolation_conservation() {
        let params = HruParams::default();
        let mut state = HruState::default();

        let liquid_in = 30.0;
        let (runoff, infil) = step_wflow_infiltration(liquid_in, &mut state, &params, 86400.0);
        assert!((liquid_in - (runoff + infil)).abs() < 1e-12);

        let init_soil: f64 = state.soil_moisture_fraction.iter().zip(&params.soil_layer_thickness_m).map(|(th, tk)| th * tk * 1000.0).sum();
        let (_perc, deep_recharge) = step_wflow_percolation(infil, &mut state, &params, 86400.0);
        let final_soil: f64 = state.soil_moisture_fraction.iter().zip(&params.soil_layer_thickness_m).map(|(th, tk)| th * tk * 1000.0).sum();

        let diff = (init_soil + infil) - (final_soil + deep_recharge);
        assert!(diff.abs() < 1e-10, "Percolation mass imbalance: {diff}");
    }

    #[test]
    fn test_paddy_irrigation_conservation() {
        let mut params = HruParams::default();
        params.irrigation_trigger = true;
        params.irrigation_efficiency = 0.75;
        params.paddy_h_min_mm = 20.0;
        params.paddy_h_opt_mm = 50.0;
        params.paddy_h_max_mm = 80.0;

        let mut state = HruState {
            paddy_depth_mm: 10.0,
            ..Default::default()
        };
        let init_paddy = state.paddy_depth_mm;
        let (irrig_applied, soil_irrig, _gross_nonirrig, _ret_frac, paddy_ro, paddy_evap) =
            step_water_demand_and_irrigation(&mut state, &params, 6.0, 86400.0);
        let diff = (init_paddy + irrig_applied) - (state.paddy_depth_mm + soil_irrig + paddy_ro + paddy_evap);
        assert!(diff.abs() < 1e-12, "Paddy mass imbalance: {diff}");
        assert!(irrig_applied > 0.0 && soil_irrig > 0.0 && paddy_evap > 0.0);
    }
}

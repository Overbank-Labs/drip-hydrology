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

use crate::types::{AquiferParams, HruParams, ReachParams, SoilVec};
use serde::{Deserialize, Serialize};
use smallvec::smallvec;

trait VecParamField {
    fn assign_broadcast(&mut self, val: f64, fallback_len: usize);
    fn assign_vec(&mut self, values: Vec<f64>) -> Result<(), String>;
}

impl VecParamField for Vec<f64> {
    fn assign_broadcast(&mut self, val: f64, fallback_len: usize) {
        let n = self.len().max(fallback_len).max(1);
        *self = vec![val; n];
    }
    fn assign_vec(&mut self, values: Vec<f64>) -> Result<(), String> {
        *self = values;
        Ok(())
    }
}

impl VecParamField for SoilVec {
    fn assign_broadcast(&mut self, val: f64, fallback_len: usize) {
        let n = self.len().max(fallback_len).max(1);
        *self = smallvec![val; n];
    }
    fn assign_vec(&mut self, values: Vec<f64>) -> Result<(), String> {
        *self = SoilVec::from_vec(values);
        Ok(())
    }
}

impl VecParamField for [f64; 12] {
    fn assign_broadcast(&mut self, val: f64, _fallback_len: usize) {
        *self = [val; 12];
    }
    fn assign_vec(&mut self, values: Vec<f64>) -> Result<(), String> {
        if values.len() != 12 {
            return Err(format!("Expected exactly 12 monthly values, got {}", values.len()));
        }
        self.copy_from_slice(&values);
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParameterMeta {
    pub name: String,
    pub component: String,
    pub description: String,
    pub unit: String,
    pub min: f64,
    pub max: f64,
    pub default: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhysicsOptionMeta {
    pub stage: String,
    pub options: Vec<String>,
    pub default_option: String,
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PresetMeta {
    pub name: String,
    pub description: String,
    pub default_dt_seconds: f64,
    pub calibration_parameters: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelCatalog {
    pub physics_stages: Vec<PhysicsOptionMeta>,
    pub presets: Vec<PresetMeta>,
    pub hru_parameters: Vec<ParameterMeta>,
    pub aquifer_parameters: Vec<ParameterMeta>,
    pub reach_parameters: Vec<ParameterMeta>,
}

pub fn get_model_catalog() -> ModelCatalog {
    ModelCatalog {
        presets: vec![
            PresetMeta {
                name: "hec_hms".to_string(),
                description: "USACE HEC-HMS event & flood modeling (SCS CN + Unit Hydrograph + Muskingum)".to_string(),
                default_dt_seconds: 3600.0,
                calibration_parameters: vec![
                    "scs_curve_number".to_string(),
                    "uh_lag_hours".to_string(),
                    "muskingum_k_hours".to_string(),
                    "muskingum_x".to_string(),
                ],
            },
            PresetMeta {
                name: "vic".to_string(),
                description: "University of Washington VIC-3L macroscale land surface hydrology (VIC b-curve + ARNO)".to_string(),
                default_dt_seconds: 86400.0,
                calibration_parameters: vec![
                    "vic_b_infilt".to_string(),
                    "arno_d1".to_string(),
                    "arno_d2".to_string(),
                    "arno_d4".to_string(),
                    "canopy_max_storage_mm".to_string(),
                ],
            },
            PresetMeta {
                name: "wrf_hydro".to_string(),
                description: "NCAR WRF-Hydro / NOAA National Water Model (Noah-MP Schaake + 2D lateral Darcy + NHD Routing)".to_string(),
                default_dt_seconds: 3600.0,
                calibration_parameters: vec![
                    "noah_refkdt".to_string(),
                    "tc_hours".to_string(),
                    "manning_n".to_string(),
                    "baseflow_k".to_string(),
                ],
            },
            PresetMeta {
                name: "swat".to_string(),
                description: "USDA SWAT continuous agricultural basin model (Moisture-retention CN + Travel-time percolation + surlag)".to_string(),
                default_dt_seconds: 86400.0,
                calibration_parameters: vec![
                    "scs_curve_number".to_string(),
                    "swat_surlag".to_string(),
                    "baseflow_k".to_string(),
                    "linear_interflow_k".to_string(),
                ],
            },
            PresetMeta {
                name: "topmodel".to_string(),
                description: "Beven & Kirkby TOPMODEL hillslope topographic index model (Variable contributing area + exponential baseflow)".to_string(),
                default_dt_seconds: 86400.0,
                calibration_parameters: vec![
                    "topmodel_m".to_string(),
                    "topmodel_ln_te".to_string(),
                    "topmodel_ti_mean".to_string(),
                ],
            },
            PresetMeta {
                name: "hbv".to_string(),
                description: "SMHI HBV-96 conceptual reservoir catchment model (Beta soil routine + power-law routing)".to_string(),
                default_dt_seconds: 86400.0,
                calibration_parameters: vec![
                    "hbv_beta".to_string(),
                    "snow_melt_factor_mm_c_d".to_string(),
                    "linear_interflow_k".to_string(),
                    "baseflow_k".to_string(),
                ],
            },
            PresetMeta {
                name: "wflow_sbm".to_string(),
                description: "Deltares Wflow.jl SBM distributed land hydrology model (Gash canopy + HBV snow/glacier + Feddes ET + SBM multi-layer soil + kinematic wave)".to_string(),
                default_dt_seconds: 86400.0,
                calibration_parameters: vec![
                    "f_kv_decay_m".to_string(),
                    "canopy_max_storage_mm".to_string(),
                    "snow_melt_factor_mm_c_d".to_string(),
                    "capillary_max_depth_m".to_string(),
                ],
            },
        ],
        physics_stages: vec![
            PhysicsOptionMeta {
                stage: "rain_snow".to_string(),
                options: vec!["threshold".to_string(), "linear_ramp".to_string(), "wet_bulb".to_string()],
                default_option: "threshold".to_string(),
                description: "Partitioning of total precipitation into liquid rain and solid snowfall.".to_string(),
            },
            PhysicsOptionMeta {
                stage: "canopy".to_string(),
                options: vec!["bucket".to_string(), "rutter".to_string(), "gash".to_string(), "modified_rutter".to_string()],
                default_option: "bucket".to_string(),
                description: "Vegetation canopy interception storage and throughfall drainage.".to_string(),
            },
            PhysicsOptionMeta {
                stage: "snow".to_string(),
                options: vec!["temp_index".to_string(), "temp_index_rad".to_string(), "energy_balance_2layer".to_string(), "hbv_snow".to_string()],
                default_option: "temp_index".to_string(),
                description: "Snowpack accumulation, albedo aging, melt, and internal pore water retention/refreezing.".to_string(),
            },
            PhysicsOptionMeta {
                stage: "et".to_string(),
                options: vec!["penman_monteith".to_string(), "priestley_taylor".to_string(), "hargreaves".to_string(), "passthrough".to_string()],
                default_option: "penman_monteith".to_string(),
                description: "Potential evapotranspiration (PET) calculation and actual evapotranspiration (AET) extraction.".to_string(),
            },
            PhysicsOptionMeta {
                stage: "infiltration".to_string(),
                options: vec![
                    "vic_variable_infiltration".to_string(),
                    "green_ampt".to_string(),
                    "curve_number".to_string(),
                    "initial_constant".to_string(),
                    "richards_1d_finite_vol".to_string(),
                    "noah_mp_schaake".to_string(),
                    "swat_curve_number".to_string(),
                    "topmodel_saturation".to_string(),
                    "hbv_beta".to_string(),
                    "wflow_sbm".to_string(),
                ],
                default_option: "vic_variable_infiltration".to_string(),
                description: "Partitioning of ground surface liquid water into infiltration and fast surface runoff.".to_string(),
            },
            PhysicsOptionMeta {
                stage: "percolation".to_string(),
                options: vec![
                    "brooks_corey".to_string(),
                    "van_genuchten".to_string(),
                    "linear_bucket".to_string(),
                    "swat_storage_routing".to_string(),
                    "wflow_sbm".to_string(),
                ],
                default_option: "brooks_corey".to_string(),
                description: "Multi-layer vertical soil unsaturated moisture redistribution and deep recharge.".to_string(),
            },
            PhysicsOptionMeta {
                stage: "baseflow".to_string(),
                options: vec!["arno".to_string(), "topmodel".to_string(), "linear_reservoir".to_string(), "power_law".to_string(), "wflow_sbm".to_string()],
                default_option: "arno".to_string(),
                description: "Vadose zone interflow and bottom soil layer drainage into river channel.".to_string(),
            },
            PhysicsOptionMeta {
                stage: "transform".to_string(),
                options: vec![
                    "passthrough".to_string(),
                    "scs_unit_hydrograph".to_string(),
                    "clark_unit_hydrograph".to_string(),
                    "custom_unit_hydrograph".to_string(),
                    "swat_surface_lag".to_string(),
                    "kinematic_wave".to_string(),
                ],
                default_option: "passthrough".to_string(),
                description: "Overland runoff transformation to direct runoff hydrograph (SCS UH, Clark UH, Custom UH, SWAT surlag).".to_string(),
            },
            PhysicsOptionMeta {
                stage: "groundwater".to_string(),
                options: vec!["passive".to_string(), "linear_reservoir".to_string(), "nonlinear_power_law".to_string(), "unconfined_water_table".to_string(), "karst_dual_porosity".to_string(), "wflow_sbm".to_string()],
                default_option: "unconfined_water_table".to_string(),
                description: "Subsurface groundwater aquifer storage, water table depth, and capillary rise.".to_string(),
            },
            PhysicsOptionMeta {
                stage: "lateral_gw".to_string(),
                options: vec!["isolated".to_string(), "topographic_boussinesq".to_string(), "darcy_network".to_string()],
                default_option: "isolated".to_string(),
                description: "2D lateral Darcy flow across connected aquifer cells.".to_string(),
            },
            PhysicsOptionMeta {
                stage: "stream_aquifer".to_string(),
                options: vec!["one_way_gaining".to_string(), "riverbed_conductance".to_string()],
                default_option: "one_way_gaining".to_string(),
                description: "Coupling between channel water stage and groundwater head (gaining / losing reaches).".to_string(),
            },
            PhysicsOptionMeta {
                stage: "routing".to_string(),
                options: vec![
                    "muskingum_cunge".to_string(),
                    "impulse_response".to_string(),
                    "kinematic_wave".to_string(),
                    "lumped_lag".to_string(),
                    "muskingum".to_string(),
                    "level_pool_reservoir".to_string(),
                ],
                default_option: "muskingum_cunge".to_string(),
                description: "Channel streamflow routing through the river network DAG or inline reservoirs.".to_string(),
            },
        ],
        hru_parameters: hru_parameter_catalog(),
        aquifer_parameters: aquifer_parameter_catalog(),
        reach_parameters: reach_parameter_catalog(),
    }
}

/// Validate parameters against physical laws.
pub fn validate_params(
    hru: &HruParams,
    aquifer: &AquiferParams,
    reach: &ReachParams,
) -> Result<(), String> {
    if !hru.area_m2.is_finite() || hru.area_m2 <= 0.0 {
        return Err("HRU area_m2 must be finite and positive".to_string());
    }
    if hru.soil_layer_thickness_m.is_empty() {
        return Err("HRU must have at least one soil layer".to_string());
    }

    let n = hru.soil_layer_thickness_m.len();
    for i in 0..n {
        let thick = hru.soil_layer_thickness_m[i];
        if !thick.is_finite() || thick <= 0.0 {
            return Err(format!("Soil layer {i} thickness must be finite and positive"));
        }
        let phi = hru.soil_porosity.get(i).copied().unwrap_or(0.40);
        let fc = hru.soil_field_capacity.get(i).copied().unwrap_or(0.25);
        let wp = hru.soil_wilting_point.get(i).copied().unwrap_or(0.15);
        let res = hru.soil_residual_moisture.get(i).copied().unwrap_or(0.05);

        if !(res.is_finite() && wp.is_finite() && fc.is_finite() && phi.is_finite())
            || !(0.0 <= res && res <= wp && wp <= fc && fc <= phi && phi <= 1.0)
        {
            return Err(format!(
                "Soil moisture constraints violated in layer {i}: expected 0 <= residual({res}) <= wilting({wp}) <= field_capacity({fc}) <= porosity({phi}) <= 1"
            ));
        }
    }

    if !aquifer.area_m2.is_finite() || aquifer.area_m2 <= 0.0 {
        return Err("Aquifer area_m2 must be finite and positive".to_string());
    }
    if !aquifer.specific_yield.is_finite() || aquifer.specific_yield <= 0.0 || aquifer.specific_yield >= 1.0 {
        return Err("Aquifer specific_yield must be between 0 and 1".to_string());
    }

    if !reach.length_m.is_finite()
        || !reach.slope.is_finite()
        || !reach.bottom_width_m.is_finite()
        || !reach.manning_n.is_finite()
        || reach.length_m <= 0.0
        || reach.slope <= 0.0
        || reach.bottom_width_m <= 0.0
        || reach.manning_n <= 0.0
    {
        return Err("Reach geometry (length, slope, bottom_width, manning_n) must be finite and strictly positive".to_string());
    }

    Ok(())
}

/// Export full catalog as JSON string.
pub fn export_catalog_json() -> String {
    let cat = get_model_catalog();
    serde_json::to_string_pretty(&cat).unwrap_or_else(|_| "{}".to_string())
}

#[macro_export]
macro_rules! for_each_hru_f64_param {
    ($m:ident) => {
        $m!(area_m2, "area_m2", "hru", "Surface plan area of the HRU", "m²", 1.0, 1e10, 1_000_000.0);
        $m!(elevation_m, "elevation_m", "hru", "Mean elevation above sea level", "m", -500.0, 9000.0, 500.0);
        $m!(latitude_rad, "latitude_rad", "hru", "Latitude in radians", "rad", -1.57, 1.57, 0.785);
        $m!(canopy_max_storage_mm, "canopy_max_storage_mm", "canopy", "Maximum water storage capacity of the vegetation canopy", "mm", 0.0, 20.0, 2.0);
        $m!(canopy_drainage_coeff, "canopy_drainage_coeff", "canopy", "Canopy drainage decay rate", "1/h", 0.0, 1.0, 0.05);
        $m!(snow_t_thresh_c, "snow_t_thresh_c", "snow", "Threshold temperature for rain/snow separation", "°C", -5.0, 5.0, 0.5);
        $m!(snow_melt_factor_mm_c_d, "snow_melt_factor_mm_c_d", "snow", "Degree-day snowmelt factor", "mm/(°C·day)", 0.5, 15.0, 3.5);
        $m!(snow_melt_factor_rad, "snow_melt_factor_rad", "snow", "Radiation snowmelt coefficient", "mm/(W/m²·day)", 0.0, 0.2, 0.015);
        $m!(snow_albedo_max, "snow_albedo_max", "snow", "Maximum fresh snow albedo", "dimensionless", 0.5, 0.98, 0.85);
        $m!(snow_albedo_min, "snow_albedo_min", "snow", "Minimum aged snow albedo", "dimensionless", 0.2, 0.7, 0.45);
        $m!(albedo_decay_rate, "albedo_decay_rate", "snow", "Daily snow albedo exponential decay rate", "1/day", 0.0, 0.5, 0.02);
        $m!(albedo_refresh_snow_mm, "albedo_refresh_snow_mm", "snow", "Fresh snowfall depth to reset albedo", "mm", 0.1, 50.0, 5.0);
        $m!(vic_b_infilt, "vic_b_infilt", "infiltration", "VIC variable infiltration curve shape exponent", "dimensionless", 0.001, 1.5, 0.2);
        $m!(green_ampt_ksat_mm_h, "green_ampt_ksat_mm_h", "infiltration", "Green-Ampt saturated hydraulic conductivity", "mm/h", 0.01, 500.0, 10.0);
        $m!(green_ampt_suction_mm, "green_ampt_suction_mm", "infiltration", "Green-Ampt wetting front suction head", "mm", 1.0, 1000.0, 100.0);
        $m!(scs_curve_number, "scs_curve_number", "infiltration", "SCS runoff curve number", "dimensionless", 30.0, 98.0, 75.0);
        $m!(arno_d1, "arno_d1", "baseflow", "ARNO maximum baseflow rate", "mm/day", 0.0, 100.0, 15.0);
        $m!(arno_d2, "arno_d2", "baseflow", "ARNO threshold storage fraction", "fraction", 0.05, 0.99, 0.6);
        $m!(arno_d3, "arno_d3", "baseflow", "ARNO linear baseflow fraction", "fraction", 0.0, 1.0, 0.2);
        $m!(arno_d4, "arno_d4", "baseflow", "ARNO nonlinear baseflow exponent", "dimensionless", 1.0, 5.0, 2.0);
        $m!(topmodel_ln_te, "topmodel_ln_te", "baseflow", "TOPMODEL effective lateral transmissivity ln(Te)", "ln(m²/h)", -5.0, 10.0, 3.0);
        $m!(topmodel_m, "topmodel_m", "infiltration", "TOPMODEL exponential decay scaling parameter m", "m", 0.001, 0.5, 0.03);
        $m!(topmodel_ti_mean, "topmodel_ti_mean", "infiltration", "TOPMODEL mean topographic index ln(a/tan b)", "dimensionless", 1.0, 25.0, 8.5);
        $m!(linear_interflow_k, "linear_interflow_k", "baseflow", "Linear interflow recession rate", "1/day", 0.0, 1.0, 0.05);
        $m!(impervious_fraction, "impervious_fraction", "infiltration", "Directly connected impervious fraction", "fraction", 0.0, 1.0, 0.0);
        $m!(initial_loss_mm, "initial_loss_mm", "infiltration", "Initial abstraction loss capacity", "mm", 0.0, 200.0, 10.0);
        $m!(constant_loss_rate_mm_h, "constant_loss_rate_mm_h", "infiltration", "Constant infiltration loss rate", "mm/h", 0.0, 100.0, 2.5);
        $m!(uh_lag_hours, "uh_lag_hours", "transform", "SCS Unit Hydrograph basin lag time", "hours", 0.1, 100.0, 2.0);
        $m!(tc_hours, "tc_hours", "transform", "Clark Unit Hydrograph time of concentration", "hours", 0.1, 100.0, 2.5);
        $m!(clark_r_hours, "clark_r_hours", "transform", "Clark Unit Hydrograph storage attenuation coefficient", "hours", 0.1, 100.0, 3.0);
        $m!(noah_refkdt, "noah_refkdt", "infiltration", "Noah-MP / WRF-Hydro surface infiltration parameter refkdt", "dimensionless", 0.1, 15.0, 3.0);
        $m!(swat_surlag, "swat_surlag", "transform", "SWAT surface runoff lag coefficient", "dimensionless", 0.1, 24.0, 4.0);
        $m!(hbv_beta, "hbv_beta", "infiltration", "HBV soil routine infiltration shape exponent beta", "dimensionless", 0.5, 7.0, 2.0);
        $m!(overland_manning_n, "overland_manning_n", "transform", "Overland flow Manning roughness coefficient", "s/m^(1/3)", 0.005, 0.8, 0.15);
        $m!(slope, "slope", "transform", "Overland surface slope", "m/m", 1e-5, 1.0, 0.01);
        $m!(flow_length_m, "flow_length_m", "transform", "Overland flow path length across cell", "m", 1.0, 50_000.0, 1000.0);
        $m!(gash_r_bar_mm_h, "gash_r_bar_mm_h", "canopy", "Gash mean rainfall intensity onto saturated canopy", "mm/h", 0.05, 50.0, 1.0);
        $m!(gash_evap_wet_mm_h, "gash_evap_wet_mm_h", "canopy", "Gash mean wet canopy evaporation rate", "mm/h", 0.01, 5.0, 0.1);
        $m!(canopy_gap_fraction, "canopy_gap_fraction", "canopy", "Canopy free throughfall gap fraction", "fraction", 0.0, 1.0, 0.15);
        $m!(stemflow_fraction, "stemflow_fraction", "canopy", "Canopy stemflow fraction", "fraction", 0.0, 0.5, 0.05);
        $m!(specific_leaf_storage_mm, "specific_leaf_storage_mm", "canopy", "Specific leaf storage per unit LAI", "mm", 0.0, 5.0, 0.2);
        $m!(storage_wood_mm, "storage_wood_mm", "canopy", "Woody vegetation interception storage capacity", "mm", 0.0, 10.0, 0.5);
        $m!(canopy_k_extinction, "canopy_k_extinction", "canopy", "Beer-Lambert canopy light extinction coefficient", "dimensionless", 0.05, 2.0, 0.5);
        $m!(snow_refreeze_factor, "snow_refreeze_factor", "snow", "HBV snowpack refreezing coefficient", "dimensionless", 0.0, 1.0, 0.05);
        $m!(snow_whc, "snow_whc", "snow", "Snowpack liquid water holding capacity fraction", "fraction", 0.0, 0.5, 0.10);
        $m!(glacier_fraction, "glacier_fraction", "snow", "Fraction of HRU covered by glacier", "fraction", 0.0, 1.0, 0.0);
        $m!(glacier_melt_factor_mm_c_d, "glacier_melt_factor_mm_c_d", "snow", "Glacier degree-day melt factor", "mm/(°C·day)", 0.5, 20.0, 5.0);
        $m!(glacier_melt_t_thresh_c, "glacier_melt_t_thresh_c", "snow", "Glacier melt threshold temperature", "°C", -5.0, 5.0, 0.0);
        $m!(glacier_snow_to_ice_rate, "glacier_snow_to_ice_rate", "snow", "HBV-light snow-to-ice conversion rate", "1/day", 0.0, 0.1, 0.003);
        $m!(feddes_h1_cm, "feddes_h1_cm", "et", "Feddes anoxic pressure head h1", "cm", -500.0, 0.0, -10.0);
        $m!(feddes_h2_cm, "feddes_h2_cm", "et", "Feddes field capacity pressure head h2", "cm", -1000.0, 0.0, -100.0);
        $m!(feddes_h3_low_cm, "feddes_h3_low_cm", "et", "Feddes critical head h3 at low transpiration (Tp <= 1 mm/d)", "cm", -5000.0, -50.0, -800.0);
        $m!(feddes_h3_high_cm, "feddes_h3_high_cm", "et", "Feddes critical head h3 at high transpiration (Tp >= 5 mm/d)", "cm", -5000.0, -50.0, -400.0);
        $m!(feddes_h4_cm, "feddes_h4_cm", "et", "Feddes wilting point pressure head h4", "cm", -30000.0, -500.0, -16000.0);
        $m!(feddes_alpha_h1, "feddes_alpha_h1", "et", "Feddes root uptake factor at h1 (anoxia)", "dimensionless", 0.0, 1.0, 1.0);
        $m!(air_entry_pressure_head_cm, "air_entry_pressure_head_cm", "percolation", "Brooks-Corey air entry pressure head", "cm", 1.0, 500.0, 10.0);
        $m!(f_kv_decay_m, "f_kv_decay_m", "percolation", "Wflow SBM vertical Ksat exponential decay coefficient", "1/m", 0.01, 10.0, 1.0);
        $m!(z_exp_m, "z_exp_m", "percolation", "Depth limit for exponential-constant Ksat profile", "m", 0.1, 20.0, 1.5);
        $m!(compacted_fraction, "compacted_fraction", "infiltration", "Fraction of HRU with compacted soil", "fraction", 0.0, 1.0, 0.0);
        $m!(compacted_infil_factor, "compacted_infil_factor", "infiltration", "Compacted soil infiltration reduction factor", "fraction", 0.01, 1.0, 0.1);
        $m!(w_soil, "w_soil", "infiltration", "Near-surface soil temperature weighting coefficient", "dimensionless", 0.0, 1.0, 0.1125);
        $m!(f_red_frozen, "f_red_frozen", "infiltration", "Frozen soil infiltration reduction factor", "dimensionless", 0.001, 1.0, 0.038);
        $m!(capillary_max_depth_m, "capillary_max_depth_m", "groundwater", "Critical water table depth for capillary rise", "m", 0.1, 20.0, 2.0);
        $m!(capillary_n, "capillary_n", "groundwater", "Capillary rise empirical exponent", "dimensionless", 0.5, 5.0, 2.0);
        $m!(max_leakage_mm_d, "max_leakage_mm_d", "groundwater", "SBM maximum deep saturated zone leakage rate", "mm/day", 0.0, 100.0, 0.0);
        $m!(non_irrigation_gross_demand_mm_d, "non_irrigation_gross_demand_mm_d", "infiltration", "Gross non-irrigation water demand", "mm/day", 0.0, 100.0, 0.0);
        $m!(non_irrigation_net_demand_mm_d, "non_irrigation_net_demand_mm_d", "infiltration", "Net non-irrigation water demand", "mm/day", 0.0, 100.0, 0.0);
        $m!(irrigation_efficiency, "irrigation_efficiency", "infiltration", "Irrigation application efficiency", "fraction", 0.1, 1.0, 1.0);
        $m!(irrigation_max_rate_mm_d, "irrigation_max_rate_mm_d", "infiltration", "Maximum irrigation application rate", "mm/day", 0.0, 200.0, 25.0);
        $m!(paddy_h_min_mm, "paddy_h_min_mm", "infiltration", "Paddy minimum ponding depth", "mm", 0.0, 500.0, 20.0);
        $m!(paddy_h_opt_mm, "paddy_h_opt_mm", "infiltration", "Paddy optimal ponding depth", "mm", 0.0, 500.0, 50.0);
        $m!(paddy_h_max_mm, "paddy_h_max_mm", "infiltration", "Paddy spillway maximum ponding depth", "mm", 0.0, 500.0, 80.0);
        $m!(temp_offset_c, "temp_offset_c", "hru", "Air temperature lapse offset for elevation bands", "°C", -30.0, 30.0, 0.0);
    };
}

#[macro_export]
macro_rules! for_each_hru_bool_param {
    ($m:ident) => {
        $m!(soil_infiltration_reduction_flag, "soil_infiltration_reduction_flag", "infiltration", "Enable frozen soil infiltration reduction", "flag", 0.0, 1.0, 0.0);
        $m!(feddes_reduction_flag, "feddes_reduction_flag", "et", "Enable Feddes root water uptake reduction", "flag", 0.0, 1.0, 0.0);
        $m!(irrigation_trigger, "irrigation_trigger", "infiltration", "Enable active irrigation demand", "flag", 0.0, 1.0, 0.0);
    };
}

#[macro_export]
macro_rules! for_each_hru_vec_param {
    ($m:ident) => {
        $m!(soil_layer_thickness_m, "soil_layer_thickness_m", "percolation", "Thickness of each vertical soil layer", "m", 0.01, 10.0, 0.5);
        $m!(soil_porosity, "soil_porosity", "percolation", "Saturated soil porosity per layer", "m³/m³", 0.1, 0.8, 0.43);
        $m!(soil_field_capacity, "soil_field_capacity", "percolation", "Field capacity per layer", "m³/m³", 0.05, 0.7, 0.28);
        $m!(soil_wilting_point, "soil_wilting_point", "percolation", "Permanent wilting point per layer", "m³/m³", 0.01, 0.5, 0.14);
        $m!(soil_residual_moisture, "soil_residual_moisture", "percolation", "Residual soil moisture per layer", "m³/m³", 0.0, 0.3, 0.05);
        $m!(soil_ksat_m_s, "soil_ksat_m_s", "percolation", "Saturated hydraulic conductivity per layer", "m/s", 1e-9, 1e-2, 1e-5);
        $m!(soil_brooks_corey_lambda, "soil_brooks_corey_lambda", "percolation", "Brooks-Corey pore size distribution index per layer", "dimensionless", 0.05, 2.0, 0.25);
        $m!(soil_van_genuchten_n, "soil_van_genuchten_n", "percolation", "Van Genuchten pore size parameter n per layer", "dimensionless", 1.05, 5.0, 1.45);
        $m!(uh_weights, "uh_weights", "transform", "Custom unit hydrograph ordinates", "fraction", 0.0, 1.0, 0.0);
        $m!(root_fractions, "root_fractions", "et", "Vertical root fraction distribution across soil layers", "fraction", 0.0, 1.0, 0.33);
        $m!(monthly_lai, "monthly_lai", "canopy", "12 monthly Leaf Area Index values", "m²/m²", 0.0, 12.0, 2.0);
        $m!(monthly_albedo, "monthly_albedo", "et", "12 monthly surface albedo values", "dimensionless", 0.05, 0.9, 0.18);
    };
}

#[macro_export]
macro_rules! for_each_aquifer_param {
    ($m:ident) => {
        $m!(area_m2, "aquifer_area_m2", "groundwater", "Plan area of aquifer unit", "m²", 1.0, 1e10, 1_000_000.0);
        $m!(specific_yield, "specific_yield", "groundwater", "Drainable porosity of the unconfined aquifer", "m³/m³", 0.01, 0.45, 0.15);
        $m!(hydraulic_conductivity_m_s, "hydraulic_conductivity_m_s", "groundwater", "Horizontal saturated hydraulic conductivity", "m/s", 1e-8, 1e-1, 1e-4);
        $m!(bedrock_elevation_m, "bedrock_elevation_m", "groundwater", "Bedrock bottom elevation", "m", -500.0, 9000.0, 480.0);
        $m!(ground_elevation_m, "ground_elevation_m", "groundwater", "Ground surface elevation", "m", -500.0, 9000.0, 500.0);
        $m!(baseflow_k, "baseflow_k", "groundwater", "Linear groundwater reservoir recession rate", "1/day", 0.0, 1.0, 0.02);
        $m!(baseflow_power, "baseflow_power", "groundwater", "Nonlinear power-law baseflow exponent", "dimensionless", 1.0, 5.0, 1.5);
        $m!(karst_exchange_k, "karst_exchange_k", "groundwater", "Karst conduit-matrix exchange rate", "1/day", 0.0, 1.0, 0.05);
        $m!(karst_conduit_k, "karst_conduit_k", "groundwater", "Karst rapid conduit discharge rate", "1/day", 0.0, 1.0, 0.25);
    };
}

#[macro_export]
macro_rules! for_each_reach_f64_param {
    ($m:ident) => {
        $m!(length_m, "length_m", "routing", "Channel reach length", "m", 1.0, 1e6, 5000.0);
        $m!(slope, "reach_slope", "routing", "Channel longitudinal bed slope", "m/m", 1e-5, 0.20, 0.001);
        $m!(manning_n, "manning_n", "routing", "Manning channel roughness coefficient", "s/m^(1/3)", 0.015, 0.20, 0.035);
        $m!(bottom_width_m, "bottom_width_m", "routing", "Channel bottom width", "m", 0.1, 5000.0, 10.0);
        $m!(side_slope, "side_slope", "routing", "Trapezoidal channel side slope (z:1)", "m/m", 0.0, 10.0, 1.0);
        $m!(bed_elevation_m, "bed_elevation_m", "routing", "Riverbed elevation", "m", -500.0, 9000.0, 485.0);
        $m!(bed_conductance_m2_s, "bed_conductance_m2_s", "stream_aquifer", "Riverbed hydraulic conductance", "m²/s", 0.0, 10.0, 0.05);
        $m!(muskingum_k_hours, "muskingum_k_hours", "routing", "Muskingum travel time parameter K", "hours", 0.05, 100.0, 2.0);
        $m!(muskingum_x, "muskingum_x", "routing", "Muskingum weighting parameter X", "dimensionless", 0.0, 0.5, 0.2);
        $m!(reservoir_area_m2, "reservoir_area_m2", "routing", "Reservoir surface plan area for level-pool routing", "m²", 100.0, 1e9, 100_000.0);
        $m!(weir_coeff, "weir_coeff", "routing", "Broad-crested spillway weir discharge coefficient", "m^(1/2)/s", 0.5, 3.0, 1.7);
        $m!(weir_length_m, "weir_length_m", "routing", "Spillway weir crest length", "m", 0.1, 1000.0, 10.0);
        $m!(weir_crest_elev_m, "weir_crest_elev_m", "routing", "Spillway weir crest elevation", "m", -500.0, 9000.0, 490.0);
        $m!(orifice_coeff, "orifice_coeff", "routing", "Orifice low-flow outlet discharge coefficient", "dimensionless", 0.1, 1.0, 0.6);
        $m!(orifice_area_m2, "orifice_area_m2", "routing", "Orifice outlet cross-sectional area", "m²", 0.0, 500.0, 1.0);
        $m!(orifice_center_elev_m, "orifice_center_elev_m", "routing", "Orifice center elevation", "m", -500.0, 9000.0, 486.0);
        $m!(reservoir_min_release_m3_s, "reservoir_min_release_m3_s", "routing", "Minimum environmental reservoir release flow", "m³/s", 0.0, 10_000.0, 0.0);
        $m!(reservoir_max_release_m3_s, "reservoir_max_release_m3_s", "routing", "Maximum gated reservoir release capacity (0 = uncapped)", "m³/s", 0.0, 100_000.0, 0.0);
        $m!(diversion_threshold_m3_s, "diversion_threshold_m3_s", "routing", "Flow threshold above which diversion begins", "m³/s", 0.0, 10_000.0, 0.0);
        $m!(diversion_fraction, "diversion_fraction", "routing", "Fraction of excess flow diverted", "fraction", 0.0, 1.0, 0.0);
        $m!(diversion_max_m3_s, "diversion_max_m3_s", "routing", "Maximum diversion capacity rate", "m³/s", 0.0, 10_000.0, 0.0);
    };
}

#[macro_export]
macro_rules! for_each_reach_vec_param {
    ($m:ident) => {
        $m!(unit_hydrograph_weights, "unit_hydrograph_weights", "routing", "Reach impulse-response convolution weights", "fraction", 0.0, 1.0, 0.33);
        $m!(reservoir_storage_table_m3, "reservoir_storage_table_m3", "routing", "Modified Puls storage table values", "m³", 0.0, 1e10, 0.0);
        $m!(reservoir_outflow_table_m3_s, "reservoir_outflow_table_m3_s", "routing", "Modified Puls outflow table values", "m³/s", 0.0, 1e5, 0.0);
        $m!(reservoir_target_storage_m3, "reservoir_target_storage_m3", "routing", "12-month seasonal reservoir target storage guide curve", "m³", 0.0, 1e12, 0.0);
    };
}

fn hru_parameter_catalog() -> Vec<ParameterMeta> {
    let mut out = Vec::new();
    macro_rules! push_meta {
        ($field:ident, $name:expr, $comp:expr, $desc:expr, $unit:expr, $min:expr, $max:expr, $def:expr) => {
            out.push(ParameterMeta {
                name: $name.to_string(),
                component: $comp.to_string(),
                description: $desc.to_string(),
                unit: $unit.to_string(),
                min: $min,
                max: $max,
                default: $def,
            });
        };
    }
    for_each_hru_f64_param!(push_meta);
    for_each_hru_bool_param!(push_meta);
    for_each_hru_vec_param!(push_meta);
    out
}

fn aquifer_parameter_catalog() -> Vec<ParameterMeta> {
    let mut out = Vec::new();
    macro_rules! push_meta {
        ($field:ident, $name:expr, $comp:expr, $desc:expr, $unit:expr, $min:expr, $max:expr, $def:expr) => {
            out.push(ParameterMeta {
                name: $name.to_string(),
                component: $comp.to_string(),
                description: $desc.to_string(),
                unit: $unit.to_string(),
                min: $min,
                max: $max,
                default: $def,
            });
        };
    }
    for_each_aquifer_param!(push_meta);
    out
}

fn reach_parameter_catalog() -> Vec<ParameterMeta> {
    let mut out = Vec::new();
    macro_rules! push_meta {
        ($field:ident, $name:expr, $comp:expr, $desc:expr, $unit:expr, $min:expr, $max:expr, $def:expr) => {
            out.push(ParameterMeta {
                name: $name.to_string(),
                component: $comp.to_string(),
                description: $desc.to_string(),
                unit: $unit.to_string(),
                min: $min,
                max: $max,
                default: $def,
            });
        };
    }
    for_each_reach_f64_param!(push_meta);
    out.push(ParameterMeta {
        name: "lag_steps".to_string(),
        component: "routing".to_string(),
        description: "Lumped lag in timesteps".to_string(),
        unit: "steps".to_string(),
        min: 0.0,
        max: 1000.0,
        default: 1.0,
    });
    for_each_reach_vec_param!(push_meta);
    out
}

/// Canonical list of all valid HRU parameter names (including aliases like `f_kv`, `lai`, `albedo`).
pub fn valid_hru_param_names() -> Vec<&'static str> {
    let mut names = vec!["f_kv", "lai", "albedo"];
    macro_rules! push_name {
        ($field:ident, $name:expr, $comp:expr, $desc:expr, $unit:expr, $min:expr, $max:expr, $def:expr) => {
            names.push($name);
        };
    }
    for_each_hru_f64_param!(push_name);
    for_each_hru_bool_param!(push_name);
    for_each_hru_vec_param!(push_name);
    names
}

/// Returns true if `name` is a per-HRU or per-reach vector parameter (e.g. soil layers, monthly LAI, reservoir tables).
pub fn is_vector_param_name(name: &str) -> bool {
    if matches!(name, "lai" | "albedo") {
        return true;
    }
    macro_rules! check_vec {
        ($field:ident, $pname:expr, $comp:expr, $desc:expr, $unit:expr, $min:expr, $max:expr, $def:expr) => {
            if name == $pname {
                return true;
            }
        };
    }
    for_each_hru_vec_param!(check_vec);
    for_each_reach_vec_param!(check_vec);
    false
}

impl HruParams {
    pub fn set_scalar_param(&mut self, name: &str, val: f64) -> bool {
        let canon = match name {
            "f_kv" => "f_kv_decay_m",
            "lai" => "monthly_lai",
            "albedo" => "monthly_albedo",
            other => other,
        };
        macro_rules! set_f64 {
            ($field:ident, $pname:expr, $comp:expr, $desc:expr, $unit:expr, $min:expr, $max:expr, $def:expr) => {
                if canon == $pname {
                    self.$field = val;
                    return true;
                }
            };
        }
        for_each_hru_f64_param!(set_f64);

        macro_rules! set_bool {
            ($field:ident, $pname:expr, $comp:expr, $desc:expr, $unit:expr, $min:expr, $max:expr, $def:expr) => {
                if canon == $pname {
                    self.$field = val != 0.0;
                    return true;
                }
            };
        }
        for_each_hru_bool_param!(set_bool);

        macro_rules! set_vec_bcast {
            ($field:ident, $pname:expr, $comp:expr, $desc:expr, $unit:expr, $min:expr, $max:expr, $def:expr) => {
                if canon == $pname {
                    let fallback = self.soil_layer_thickness_m.len();
                    self.$field.assign_broadcast(val, fallback);
                    return true;
                }
            };
        }
        for_each_hru_vec_param!(set_vec_bcast);
        false
    }

    pub fn get_scalar_param(&self, name: &str) -> Option<f64> {
        let canon = match name {
            "f_kv" => "f_kv_decay_m",
            "lai" => "monthly_lai",
            "albedo" => "monthly_albedo",
            other => other,
        };
        macro_rules! get_f64 {
            ($field:ident, $pname:expr, $comp:expr, $desc:expr, $unit:expr, $min:expr, $max:expr, $def:expr) => {
                if canon == $pname {
                    return Some(self.$field);
                }
            };
        }
        for_each_hru_f64_param!(get_f64);

        macro_rules! get_bool {
            ($field:ident, $pname:expr, $comp:expr, $desc:expr, $unit:expr, $min:expr, $max:expr, $def:expr) => {
                if canon == $pname {
                    return Some(if self.$field { 1.0 } else { 0.0 });
                }
            };
        }
        for_each_hru_bool_param!(get_bool);

        macro_rules! get_vec {
            ($field:ident, $pname:expr, $comp:expr, $desc:expr, $unit:expr, $min:expr, $max:expr, $def:expr) => {
                if canon == $pname {
                    return self.$field.first().copied();
                }
            };
        }
        for_each_hru_vec_param!(get_vec);
        None
    }

    pub fn set_vec_param(&mut self, name: &str, values: Vec<f64>) -> Result<bool, String> {
        let canon = match name {
            "lai" => "monthly_lai",
            "albedo" => "monthly_albedo",
            other => other,
        };
        if (canon == "monthly_lai" || canon == "monthly_albedo") && values.len() != 12 {
            return Err(format!("{canon} must have exactly 12 values"));
        }
        macro_rules! set_vec {
            ($field:ident, $pname:expr, $comp:expr, $desc:expr, $unit:expr, $min:expr, $max:expr, $def:expr) => {
                if canon == $pname {
                    self.$field.assign_vec(values)?;
                    return Ok(true);
                }
            };
        }
        for_each_hru_vec_param!(set_vec);
        Ok(false)
    }
}

impl AquiferParams {
    pub fn set_scalar_param(&mut self, name: &str, val: f64) -> bool {
        macro_rules! set_f64 {
            ($field:ident, $pname:expr, $comp:expr, $desc:expr, $unit:expr, $min:expr, $max:expr, $def:expr) => {
                if name == $pname || (name == "area_m2" && $pname == "aquifer_area_m2") {
                    self.$field = val;
                    return true;
                }
            };
        }
        for_each_aquifer_param!(set_f64);
        false
    }

    pub fn get_scalar_param(&self, name: &str) -> Option<f64> {
        macro_rules! get_f64 {
            ($field:ident, $pname:expr, $comp:expr, $desc:expr, $unit:expr, $min:expr, $max:expr, $def:expr) => {
                if name == $pname {
                    return Some(self.$field);
                }
            };
        }
        for_each_aquifer_param!(get_f64);
        None
    }
}

impl ReachParams {
    pub fn set_scalar_param(&mut self, name: &str, val: f64) -> bool {
        let canon = match name {
            "reach_length_m" => "length_m",
            "reach_width_m" => "bottom_width_m",
            other => other,
        };
        if canon == "lag_steps" {
            self.lag_steps = val.max(0.0) as usize;
            return true;
        }
        if canon == "reservoir_direct_atmosphere" {
            self.reservoir_direct_atmosphere = val != 0.0;
            return true;
        }
        macro_rules! set_f64 {
            ($field:ident, $pname:expr, $comp:expr, $desc:expr, $unit:expr, $min:expr, $max:expr, $def:expr) => {
                if canon == $pname {
                    self.$field = val;
                    return true;
                }
            };
        }
        for_each_reach_f64_param!(set_f64);
        false
    }

    pub fn get_scalar_param(&self, name: &str) -> Option<f64> {
        let canon = match name {
            "reach_length_m" => "length_m",
            "reach_width_m" => "bottom_width_m",
            other => other,
        };
        if canon == "lag_steps" {
            return Some(self.lag_steps as f64);
        }
        if canon == "reservoir_direct_atmosphere" {
            return Some(if self.reservoir_direct_atmosphere { 1.0 } else { 0.0 });
        }
        macro_rules! get_f64 {
            ($field:ident, $pname:expr, $comp:expr, $desc:expr, $unit:expr, $min:expr, $max:expr, $def:expr) => {
                if canon == $pname {
                    return Some(self.$field);
                }
            };
        }
        for_each_reach_f64_param!(get_f64);
        None
    }

    pub fn set_vec_param(&mut self, name: &str, values: Vec<f64>) -> bool {
        macro_rules! set_vec {
            ($field:ident, $pname:expr, $comp:expr, $desc:expr, $unit:expr, $min:expr, $max:expr, $def:expr) => {
                if name == $pname {
                    self.$field = values;
                    return true;
                }
            };
        }
        for_each_reach_vec_param!(set_vec);
        false
    }
}

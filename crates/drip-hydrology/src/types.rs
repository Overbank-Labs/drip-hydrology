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

use crate::config::{InfiltrationOption, RoutingOption, TransformOption};
use serde::{Deserialize, Serialize};
use smallvec::{smallvec, SmallVec};

/// Inline stack-allocated soil layer vector (0 heap allocations for up to 4 vertical soil layers).
pub type SoilVec = SmallVec<[f64; 4]>;

/// Weather and atmospheric forcing for a single timestep.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Forcing {
    /// Total precipitation over the timestep in mm.
    pub precip_mm: f64,
    /// Average air temperature in °C.
    pub temp_c: f64,
    /// Minimum air temperature in °C.
    pub temp_min_c: f64,
    /// Maximum air temperature in °C.
    pub temp_max_c: f64,
    /// Downward shortwave solar radiation in W/m².
    pub solar_rad_w_m2: f64,
    /// Atmospheric vapor pressure in kPa.
    pub vapor_pressure_kpa: f64,
    /// Wind speed at reference height in m/s.
    pub wind_speed_m_s: f64,
    /// Optional pre-computed potential evapotranspiration in mm.
    pub pet_mm: Option<f64>,
    /// Optional calendar month (1..=12) for dynamic monthly LAI, albedo, and rule curves.
    pub month: Option<u8>,
    /// Optional day of year (1.0..=366.0) for exact astronomical radiation and seasonality.
    #[serde(default)]
    pub day_of_year: Option<f64>,
    /// Optional local solar hour of day [0.0, 24.0) for sub-daily diurnal radiation/ET/melt.
    #[serde(default)]
    pub hour_of_day: Option<f64>,
}

impl Default for Forcing {
    fn default() -> Self {
        Self {
            precip_mm: 0.0,
            temp_c: 15.0,
            temp_min_c: 10.0,
            temp_max_c: 20.0,
            solar_rad_w_m2: 200.0,
            vapor_pressure_kpa: 1.2,
            wind_speed_m_s: 2.0,
            pet_mm: None,
            month: None,
            day_of_year: None,
            hour_of_day: None,
        }
    }
}

/// Physical and empirical parameters for a Hydrologic Response Unit (HRU).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HruParams {
    /// Surface plan area in m².
    pub area_m2: f64,
    /// Mean elevation in meters above sea level.
    pub elevation_m: f64,
    /// Latitude in radians (for extraterrestrial radiation calculation).
    pub latitude_rad: f64,
    /// Maximum canopy storage capacity in mm.
    pub canopy_max_storage_mm: f64,
    /// Canopy drainage exponential decay rate (Rutter model) in 1/h.
    pub canopy_drainage_coeff: f64,
    /// Rain/Snow partitioning threshold temperature in °C.
    pub snow_t_thresh_c: f64,
    /// Snow degree-day melt factor in mm / (°C · day).
    pub snow_melt_factor_mm_c_d: f64,
    /// Radiation melt coefficient in mm / (W/m² · day).
    pub snow_melt_factor_rad: f64,
    /// Maximum fresh snow albedo [0, 1].
    pub snow_albedo_max: f64,
    /// Minimum aged snow albedo [0, 1].
    pub snow_albedo_min: f64,
    /// Daily albedo exponential decay rate.
    pub albedo_decay_rate: f64,
    /// Fresh snowfall depth required to fully reset albedo in mm.
    pub albedo_refresh_snow_mm: f64,
    /// VIC variable infiltration curve shape parameter b [dimensionless, typically 0.01 - 0.5].
    pub vic_b_infilt: f64,
    /// Green-Ampt saturated hydraulic conductivity in mm/h.
    pub green_ampt_ksat_mm_h: f64,
    /// Green-Ampt wetting front suction head in mm.
    pub green_ampt_suction_mm: f64,
    /// SCS Runoff Curve Number (1 - 100).
    pub scs_curve_number: f64,
    /// Thickness of each vertical soil layer in meters (length L, e.g. [0.1, 0.4, 1.0]).
    pub soil_layer_thickness_m: SoilVec,
    /// Saturated soil porosity per layer [m³/m³].
    pub soil_porosity: SoilVec,
    /// Field capacity per layer [m³/m³].
    pub soil_field_capacity: SoilVec,
    /// Permanent wilting point per layer [m³/m³].
    pub soil_wilting_point: SoilVec,
    /// Residual soil moisture per layer [m³/m³].
    pub soil_residual_moisture: SoilVec,
    /// Saturated hydraulic conductivity per layer in m/s.
    pub soil_ksat_m_s: SoilVec,
    /// Brooks-Corey pore size distribution index lambda per layer.
    pub soil_brooks_corey_lambda: SoilVec,
    /// Van Genuchten n parameter per layer.
    pub soil_van_genuchten_n: SoilVec,
    /// ARNO baseflow parameter: maximum baseflow in mm/day.
    pub arno_d1: f64,
    /// ARNO baseflow parameter: threshold storage fraction for non-linear baseflow.
    pub arno_d2: f64,
    /// ARNO baseflow parameter: linear baseflow fraction.
    pub arno_d3: f64,
    /// ARNO baseflow parameter: non-linear baseflow exponent.
    pub arno_d4: f64,
    /// TOPMODEL parameter: effective lateral transmissivity parameter ln(Te).
    pub topmodel_ln_te: f64,
    /// TOPMODEL parameter: scaling parameter m in meters.
    pub topmodel_m: f64,
    /// TOPMODEL parameter: mean topographic index ln(a / tan(beta)).
    pub topmodel_ti_mean: f64,
    /// Linear interflow drainage rate (1/day) from middle/perched soil layer.
    pub linear_interflow_k: f64,
    /// Directly connected impervious area fraction [0, 1].
    pub impervious_fraction: f64,
    /// Initial loss abstraction capacity in mm (for InitialConstant infiltration).
    pub initial_loss_mm: f64,
    /// Constant infiltration capacity in mm/h (for InitialConstant infiltration).
    pub constant_loss_rate_mm_h: f64,
    /// SCS Unit Hydrograph lag time in hours.
    pub uh_lag_hours: f64,
    /// Clark Unit Hydrograph time of concentration in hours.
    pub tc_hours: f64,
    /// Clark Unit Hydrograph storage attenuation coefficient in hours.
    pub clark_r_hours: f64,
    /// Custom unit hydrograph ordinates/weights.
    pub uh_weights: Vec<f64>,
    /// Noah-MP / WRF-Hydro surface runoff infiltration parameter refkdt.
    pub noah_refkdt: f64,
    /// SWAT surface runoff lag coefficient (surlag).
    pub swat_surlag: f64,
    /// HBV infiltration shape exponent beta.
    pub hbv_beta: f64,
    /// Vertical root fraction distribution across soil layers.
    pub root_fractions: SoilVec,
    /// 12 monthly Leaf Area Index (LAI) values in m²/m² (Jan..=Dec).
    pub monthly_lai: [f64; 12],
    /// 12 monthly surface vegetation albedo values (Jan..=Dec).
    pub monthly_albedo: [f64; 12],
    /// Overland flow Manning's roughness coefficient n (s / m^(1/3)).
    #[serde(default = "default_overland_manning")]
    pub overland_manning_n: f64,
    /// Overland surface slope (m/m).
    #[serde(default = "default_slope")]
    pub slope: f64,
    /// Overland flow path length across cell in meters.
    #[serde(default = "default_flow_length")]
    pub flow_length_m: f64,
    /// Gash canopy average precipitation intensity onto saturated canopy in mm/h.
    #[serde(default = "default_gash_r_bar")]
    pub gash_r_bar_mm_h: f64,
    /// Gash canopy average evaporation rate from wet canopy in mm/h.
    #[serde(default = "default_gash_evap_wet")]
    pub gash_evap_wet_mm_h: f64,
    /// Canopy gap fraction / free throughfall coefficient p [0, 1].
    #[serde(default = "default_canopy_gap_fraction")]
    pub canopy_gap_fraction: f64,
    /// Stemflow fraction p_t [0, 1].
    #[serde(default = "default_stemflow_fraction")]
    pub stemflow_fraction: f64,
    /// Specific leaf storage in mm (for LAI-based canopy storage).
    #[serde(default = "default_specific_leaf_storage")]
    pub specific_leaf_storage_mm: f64,
    /// Storage of woody part of vegetation in mm.
    #[serde(default = "default_storage_wood")]
    pub storage_wood_mm: f64,
    /// Canopy light extinction coefficient k.
    #[serde(default = "default_canopy_k_extinction")]
    pub canopy_k_extinction: f64,
    /// Snow refreezing coefficient (Wflow HBV-96 default 0.05).
    #[serde(default = "default_snow_refreeze_factor")]
    pub snow_refreeze_factor: f64,
    /// Snow water holding capacity fraction (Wflow HBV-96 default 0.10).
    #[serde(default = "default_snow_whc")]
    pub snow_whc: f64,
    /// Fraction of cell covered by glacier [0, 1].
    #[serde(default)]
    pub glacier_fraction: f64,
    /// Glacier melt degree-day factor in mm / (°C · day).
    #[serde(default = "default_glacier_melt_factor")]
    pub glacier_melt_factor_mm_c_d: f64,
    /// Glacier melt threshold temperature in °C.
    #[serde(default)]
    pub glacier_melt_t_thresh_c: f64,
    /// Snow to ice conversion fraction per day (HBV-light).
    #[serde(default = "default_glacier_snow_to_ice")]
    pub glacier_snow_to_ice_rate: f64,
    /// Feddes root water uptake reduction parameter h1 (anoxic head) in cm.
    #[serde(default = "default_feddes_h1")]
    pub feddes_h1_cm: f64,
    /// Feddes root water uptake reduction parameter h2 (field capacity head) in cm.
    #[serde(default = "default_feddes_h2")]
    pub feddes_h2_cm: f64,
    /// Feddes root water uptake reduction parameter h3_low (critical head at Tp=5 mm/d) in cm.
    #[serde(default = "default_feddes_h3_low")]
    pub feddes_h3_low_cm: f64,
    /// Feddes root water uptake reduction parameter h3_high (critical head at Tp=1 mm/d) in cm.
    #[serde(default = "default_feddes_h3_high")]
    pub feddes_h3_high_cm: f64,
    /// Feddes root water uptake reduction parameter h4 (wilting point head) in cm.
    #[serde(default = "default_feddes_h4")]
    pub feddes_h4_cm: f64,
    /// Feddes alpha at h1 (1.0 for natural vegetation, 0.0 for crops).
    #[serde(default = "default_feddes_alpha_h1")]
    pub feddes_alpha_h1: f64,
    /// Air entry pressure head in cm for Brooks-Corey water retention.
    #[serde(default = "default_air_entry_head")]
    pub air_entry_pressure_head_cm: f64,
    /// SBM vertical saturated hydraulic conductivity decay rate f_Kv in 1/m.
    #[serde(default = "default_f_kv_decay")]
    pub f_kv_decay_m: f64,
    /// Depth limit for exponential_constant Ksat profile in meters.
    #[serde(default = "default_z_exp")]
    pub z_exp_m: f64,
    /// Fraction of cell with compacted soil [0, 1].
    #[serde(default)]
    pub compacted_fraction: f64,
    /// Compacted soil infiltration capacity factor.
    #[serde(default = "default_compacted_infil_factor")]
    pub compacted_infil_factor: f64,
    /// Near-surface soil temperature weighting coefficient w_soil (Wigmosta et al. 2009).
    #[serde(default = "default_w_soil")]
    pub w_soil: f64,
    /// Frozen soil infiltration reduction factor f_red_frozen.
    #[serde(default = "default_f_red_frozen")]
    pub f_red_frozen: f64,
    /// Flag to enable frozen soil infiltration reduction.
    #[serde(default)]
    pub soil_infiltration_reduction_flag: bool,
    /// Flag to enable Feddes root water uptake reduction.
    #[serde(default)]
    pub feddes_reduction_flag: bool,
    /// Critical water table depth beyond which capillary rise ceases in meters.
    #[serde(default = "default_capillary_max_depth")]
    pub capillary_max_depth_m: f64,
    /// Empirical exponent n_cap for capillary rise.
    #[serde(default = "default_capillary_n")]
    pub capillary_n: f64,
    /// SBM maximum leakage volume flux from saturated zone in mm/day.
    #[serde(default)]
    pub max_leakage_mm_d: f64,
    /// Gross non-irrigation water demand in mm/day.
    #[serde(default)]
    pub non_irrigation_gross_demand_mm_d: f64,
    /// Net non-irrigation water demand in mm/day.
    #[serde(default)]
    pub non_irrigation_net_demand_mm_d: f64,
    /// Irrigation trigger active flag.
    #[serde(default)]
    pub irrigation_trigger: bool,
    /// Irrigation application efficiency [0, 1].
    #[serde(default = "default_irrigation_efficiency")]
    pub irrigation_efficiency: f64,
    /// Maximum irrigation rate in mm/day.
    #[serde(default = "default_irrigation_max_rate")]
    pub irrigation_max_rate_mm_d: f64,
    /// Paddy irrigation minimum water depth in mm.
    #[serde(default = "default_paddy_h_min")]
    pub paddy_h_min_mm: f64,
    /// Paddy irrigation optimal water depth in mm.
    #[serde(default = "default_paddy_h_opt")]
    pub paddy_h_opt_mm: f64,
    /// Paddy irrigation maximum water depth before runoff in mm.
    #[serde(default = "default_paddy_h_max")]
    pub paddy_h_max_mm: f64,
    /// Air temperature offset in °C applied to forcing temperatures (e.g. elevation-band lapsing).
    #[serde(default)]
    pub temp_offset_c: f64,
    /// Optional per-HRU infiltration formulation override (overrides ModelConfig.infiltration).
    #[serde(default)]
    pub infiltration_override: Option<InfiltrationOption>,
    /// Optional per-HRU overland transform formulation override (overrides ModelConfig.transform).
    #[serde(default)]
    pub transform_override: Option<TransformOption>,
}

fn default_gash_r_bar() -> f64 { 1.0 }
fn default_gash_evap_wet() -> f64 { 0.1 }
fn default_canopy_gap_fraction() -> f64 { 0.15 }
fn default_stemflow_fraction() -> f64 { 0.05 }
fn default_specific_leaf_storage() -> f64 { 0.2 }
fn default_storage_wood() -> f64 { 0.5 }
fn default_canopy_k_extinction() -> f64 { 0.5 }
fn default_snow_refreeze_factor() -> f64 { 0.05 }
fn default_snow_whc() -> f64 { 0.10 }
fn default_glacier_melt_factor() -> f64 { 5.0 }
fn default_glacier_snow_to_ice() -> f64 { 0.003 }
fn default_feddes_h1() -> f64 { -10.0 }
fn default_feddes_h2() -> f64 { -100.0 }
fn default_feddes_h3_low() -> f64 { -800.0 }
fn default_feddes_h3_high() -> f64 { -400.0 }
fn default_feddes_h4() -> f64 { -16000.0 }
fn default_feddes_alpha_h1() -> f64 { 1.0 }
fn default_air_entry_head() -> f64 { 10.0 }
fn default_f_kv_decay() -> f64 { 1.0 }
fn default_z_exp() -> f64 { 1.5 }
fn default_compacted_infil_factor() -> f64 { 0.1 }
fn default_w_soil() -> f64 { 0.1125 }
fn default_f_red_frozen() -> f64 { 0.038 }
fn default_capillary_max_depth() -> f64 { 2.0 }
fn default_capillary_n() -> f64 { 2.0 }
fn default_irrigation_efficiency() -> f64 { 1.0 }
fn default_irrigation_max_rate() -> f64 { 25.0 }
fn default_paddy_h_min() -> f64 { 20.0 }
fn default_paddy_h_opt() -> f64 { 50.0 }
fn default_paddy_h_max() -> f64 { 80.0 }
fn default_soil_temp() -> f64 { 10.0 }
fn default_water_table_depth() -> f64 { 2.0 }

fn default_overland_manning() -> f64 {
    0.15
}

fn default_slope() -> f64 {
    0.01
}

fn default_flow_length() -> f64 {
    1000.0
}

impl Default for HruParams {
    fn default() -> Self {
        Self {
            area_m2: 1_000_000.0, // 1 km²
            elevation_m: 500.0,
            latitude_rad: 0.785, // ~45 deg N
            canopy_max_storage_mm: 2.0,
            canopy_drainage_coeff: 0.05,
            snow_t_thresh_c: 0.5,
            snow_melt_factor_mm_c_d: 3.5,
            snow_melt_factor_rad: 0.015,
            snow_albedo_max: 0.85,
            snow_albedo_min: 0.45,
            albedo_decay_rate: 0.02,
            albedo_refresh_snow_mm: 5.0,
            vic_b_infilt: 0.2,
            green_ampt_ksat_mm_h: 10.0,
            green_ampt_suction_mm: 100.0,
            scs_curve_number: 75.0,
            soil_layer_thickness_m: smallvec![0.1, 0.4, 1.0],
            soil_porosity: smallvec![0.45, 0.43, 0.40],
            soil_field_capacity: smallvec![0.30, 0.28, 0.26],
            soil_wilting_point: smallvec![0.15, 0.14, 0.12],
            soil_residual_moisture: smallvec![0.05, 0.05, 0.04],
            soil_ksat_m_s: smallvec![1.5e-5, 8.0e-6, 4.0e-6],
            soil_brooks_corey_lambda: smallvec![0.25, 0.25, 0.25],
            soil_van_genuchten_n: smallvec![1.5, 1.45, 1.4],
            arno_d1: 15.0,
            arno_d2: 0.6,
            arno_d3: 0.2,
            arno_d4: 2.0,
            topmodel_ln_te: 3.0,
            topmodel_m: 0.03,
            topmodel_ti_mean: 8.5,
            linear_interflow_k: 0.05,
            impervious_fraction: 0.0,
            initial_loss_mm: 10.0,
            constant_loss_rate_mm_h: 2.5,
            uh_lag_hours: 2.0,
            tc_hours: 2.5,
            clark_r_hours: 3.0,
            uh_weights: Vec::new(),
            noah_refkdt: 3.0,
            swat_surlag: 4.0,
            hbv_beta: 2.0,
            root_fractions: smallvec![0.5, 0.3, 0.2],
            monthly_lai: [2.0; 12],
            monthly_albedo: [0.18; 12],
            overland_manning_n: 0.15,
            slope: 0.01,
            flow_length_m: 1000.0,
            gash_r_bar_mm_h: 1.0,
            gash_evap_wet_mm_h: 0.1,
            canopy_gap_fraction: 0.15,
            stemflow_fraction: 0.05,
            specific_leaf_storage_mm: 0.2,
            storage_wood_mm: 0.5,
            canopy_k_extinction: 0.5,
            snow_refreeze_factor: 0.05,
            snow_whc: 0.10,
            glacier_fraction: 0.0,
            glacier_melt_factor_mm_c_d: 5.0,
            glacier_melt_t_thresh_c: 0.0,
            glacier_snow_to_ice_rate: 0.003,
            feddes_h1_cm: -10.0,
            feddes_h2_cm: -100.0,
            feddes_h3_low_cm: -800.0,
            feddes_h3_high_cm: -400.0,
            feddes_h4_cm: -16000.0,
            feddes_alpha_h1: 1.0,
            air_entry_pressure_head_cm: 10.0,
            f_kv_decay_m: 1.0,
            z_exp_m: 1.5,
            compacted_fraction: 0.0,
            compacted_infil_factor: 0.1,
            w_soil: 0.1125,
            f_red_frozen: 0.038,
            soil_infiltration_reduction_flag: false,
            feddes_reduction_flag: false,
            capillary_max_depth_m: 2.0,
            capillary_n: 2.0,
            max_leakage_mm_d: 0.0,
            non_irrigation_gross_demand_mm_d: 0.0,
            non_irrigation_net_demand_mm_d: 0.0,
            irrigation_trigger: false,
            irrigation_efficiency: 1.0,
            irrigation_max_rate_mm_d: 25.0,
            paddy_h_min_mm: 20.0,
            paddy_h_opt_mm: 50.0,
            paddy_h_max_mm: 80.0,
            temp_offset_c: 0.0,
            infiltration_override: None,
            transform_override: None,
        }
    }
}

/// Dynamic physical states of an HRU column.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HruState {
    /// Water held in canopy interception storage in mm.
    pub canopy_storage_mm: f64,
    /// Snow water equivalent (solid ice/pack) in mm.
    pub swe_mm: f64,
    /// Liquid water held in snowpack pores in mm.
    pub snow_liquid_mm: f64,
    /// Snowpack temperature in °C.
    pub snow_temp_c: f64,
    /// Snow surface albedo [0, 1].
    pub snow_albedo: f64,
    /// Volumetric soil moisture fraction per layer [m³/m³].
    pub soil_moisture_fraction: SoilVec,
    /// Accumulated initial loss satisfied so far in mm.
    pub initial_loss_satisfied_mm: f64,
    /// Accumulated event precipitation in mm (for continuous SCS Curve Number).
    pub event_precip_mm: f64,
    /// Current overland storage for Clark routing in mm.
    pub overland_storage_mm: f64,
    /// Queue of future unit hydrograph / time-area runoff ordinates in mm.
    pub runoff_queue_mm: Vec<f64>,
    /// Glacier water equivalent ice storage in mm.
    #[serde(default)]
    pub glacier_store_mm: f64,
    /// Near-surface soil temperature in °C.
    #[serde(default = "default_soil_temp")]
    pub soil_temp_c: f64,
    /// Current paddy ponding water depth in mm.
    #[serde(default)]
    pub paddy_depth_mm: f64,
    /// Current water table depth below surface in meters.
    #[serde(default = "default_water_table_depth")]
    pub water_table_depth_m: f64,
    /// Current SBM saturated zone storage in mm.
    #[serde(default)]
    pub sbm_saturated_store_mm: f64,
    /// Consecutive dry duration in seconds (for inter-event Curve Number / InitialConstant / Green-Ampt reset).
    #[serde(default)]
    pub dry_seconds: f64,
    /// Cumulative storm infiltration depth F(t) in mm for Green-Ampt wetting front tracking.
    #[serde(default)]
    pub green_ampt_cum_infil_mm: f64,
}

impl Default for HruState {
    fn default() -> Self {
        Self {
            canopy_storage_mm: 0.0,
            swe_mm: 0.0,
            snow_liquid_mm: 0.0,
            snow_temp_c: 0.0,
            snow_albedo: 0.80,
            soil_moisture_fraction: smallvec![0.25, 0.25, 0.25],
            initial_loss_satisfied_mm: 0.0,
            event_precip_mm: 0.0,
            overland_storage_mm: 0.0,
            runoff_queue_mm: Vec::new(),
            glacier_store_mm: 0.0,
            soil_temp_c: 10.0,
            paddy_depth_mm: 0.0,
            water_table_depth_m: 2.0,
            sbm_saturated_store_mm: 0.0,
            dry_seconds: 0.0,
            green_ampt_cum_infil_mm: 0.0,
        }
    }
}

/// Water fluxes computed for an HRU over a single timestep.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HruFluxes {
    pub rain_mm: f64,
    pub snow_mm: f64,
    pub throughfall_mm: f64,
    pub canopy_evap_mm: f64,
    pub snow_melt_mm: f64,
    pub snow_sublimation_mm: f64,
    pub pet_mm: f64,
    pub soil_evap_mm: f64,
    pub transpiration_mm: f64,
    pub surface_runoff_mm: f64,
    pub transformed_runoff_mm: f64,
    pub overland_flow_mm: f64,
    pub runon_mm: f64,
    pub percolation_mm: SoilVec,
    pub interflow_mm: f64,
    pub deep_recharge_mm: f64,
    pub water_balance_error_mm: f64,
    #[serde(default)]
    pub glacier_melt_mm: f64,
    #[serde(default)]
    pub leakage_mm: f64,
    #[serde(default)]
    pub irrigation_applied_mm: f64,
    #[serde(default)]
    pub return_flow_mm: f64,
}

/// Parameters for an unconfined or multi-zone aquifer unit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AquiferParams {
    /// Plan area of aquifer cell in m².
    pub area_m2: f64,
    /// Specific yield (effective drainable porosity) [0, 0.5].
    pub specific_yield: f64,
    /// Horizontal hydraulic conductivity in m/s.
    pub hydraulic_conductivity_m_s: f64,
    /// Bedrock bottom elevation in meters.
    pub bedrock_elevation_m: f64,
    /// Ground surface elevation in meters.
    pub ground_elevation_m: f64,
    /// Linear baseflow discharge constant (1/day).
    pub baseflow_k: f64,
    /// Non-linear power law exponent for baseflow (Q = a * S^b).
    pub baseflow_power: f64,
    /// Karst conduit-to-matrix exchange coefficient (1/day).
    pub karst_exchange_k: f64,
    /// Karst conduit discharge rate (1/day).
    pub karst_conduit_k: f64,
}

impl Default for AquiferParams {
    fn default() -> Self {
        Self {
            area_m2: 1_000_000.0,
            specific_yield: 0.15,
            hydraulic_conductivity_m_s: 1.0e-4,
            bedrock_elevation_m: 480.0,
            ground_elevation_m: 500.0,
            baseflow_k: 0.02,
            baseflow_power: 1.5,
            karst_exchange_k: 0.05,
            karst_conduit_k: 0.25,
        }
    }
}

/// Dynamic state of an aquifer unit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AquiferState {
    /// Groundwater hydraulic head in meters.
    pub head_m: f64,
    /// Dynamic drainable groundwater storage in mm.
    pub storage_mm: f64,
    /// Secondary/deep or matrix storage for two-reservoir and karst models in mm.
    pub deep_storage_mm: f64,
}

impl Default for AquiferState {
    fn default() -> Self {
        Self {
            head_m: 490.0,
            storage_mm: 500.0,
            deep_storage_mm: 1000.0,
        }
    }
}

/// Fluxes computed for an aquifer unit over a timestep.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AquiferFluxes {
    /// Inflow from vertical soil drainage in mm.
    pub recharge_mm: f64,
    /// Upward capillary rise flux back to root zone in mm.
    pub capillary_rise_mm: f64,
    /// Baseflow discharge to stream reach in mm.
    pub baseflow_mm: f64,
    /// Rapid conduit karst discharge in mm.
    pub karst_conduit_flow_mm: f64,
    /// Net lateral flux from adjacent aquifer cells in m³.
    pub net_lateral_m3: f64,
    /// Stream-aquifer exchange in m³ (positive = aquifer discharges to stream; negative = stream loses to aquifer).
    pub stream_exchange_m3: f64,
    /// Deep aquifer leakage leaving the modeled domain in mm.
    #[serde(default)]
    pub leakage_mm: f64,
}

/// 2D Darcy adjacency link between two lateral aquifer units.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LateralConnection {
    pub from_idx: usize,
    pub to_idx: usize,
    /// Distance between centroids in meters.
    pub distance_m: f64,
    /// Contact interface width in meters.
    pub width_m: f64,
    /// Transmissivity across the interface in m²/s.
    pub transmissivity_m2_s: f64,
}

/// Stream reach channel and routing parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReachParams {
    /// Channel reach length in meters.
    pub length_m: f64,
    /// Channel bed longitudinal slope (m/m).
    pub slope: f64,
    /// Manning's roughness coefficient n (s / m^(1/3)).
    pub manning_n: f64,
    /// Channel bottom width in meters.
    pub bottom_width_m: f64,
    /// Trapezoidal channel side slope (horizontal : 1 vertical; 0 = rectangular).
    pub side_slope: f64,
    /// Riverbed elevation in meters.
    pub bed_elevation_m: f64,
    /// Riverbed sediment hydraulic conductance in m²/s (for bi-directional exchange).
    pub bed_conductance_m2_s: f64,
    /// Index of connected aquifer unit for stream-aquifer exchange, if any.
    pub connected_aquifer_idx: Option<usize>,
    /// Unit hydrograph / impulse response convolution weights.
    pub unit_hydrograph_weights: Vec<f64>,
    /// Lumped lag in timesteps.
    pub lag_steps: usize,
    /// Optional per-reach routing formulation override (overrides ModelConfig.routing).
    pub routing_override: Option<RoutingOption>,
    /// Muskingum travel time parameter K in hours.
    pub muskingum_k_hours: f64,
    /// Muskingum dimensionless weighting factor X [0, 0.5].
    pub muskingum_x: f64,
    /// Reservoir plan surface area in m² (for LevelPoolReservoir).
    pub reservoir_area_m2: f64,
    /// Broad-crested weir discharge coefficient (SI ~1.7).
    pub weir_coeff: f64,
    /// Broad-crested spillway weir crest length in meters.
    pub weir_length_m: f64,
    /// Spillway weir crest elevation in meters.
    pub weir_crest_elev_m: f64,
    /// Orifice low-flow outlet discharge coefficient (~0.6).
    pub orifice_coeff: f64,
    /// Orifice outlet cross-sectional area in m².
    pub orifice_area_m2: f64,
    /// Orifice center elevation in meters.
    pub orifice_center_elev_m: f64,
    /// Optional reservoir storage-discharge elevation-storage table in m³.
    pub reservoir_storage_table_m3: Vec<f64>,
    /// Optional reservoir storage-discharge elevation-outflow table in m³/s.
    pub reservoir_outflow_table_m3_s: Vec<f64>,
    /// Minimum environmental release flow for managed reservoirs in m³/s.
    #[serde(default)]
    pub reservoir_min_release_m3_s: f64,
    /// Maximum gated release capacity for rule-curve reservoirs in m³/s (`0` = uncapped).
    #[serde(default)]
    pub reservoir_max_release_m3_s: f64,
    /// Optional 12-month seasonal target storage guide curve in m³ (Jan..=Dec).
    #[serde(default)]
    pub reservoir_target_storage_m3: Vec<f64>,
    /// When true, apply direct precipitation and open-water evaporation over `reservoir_area_m2`.
    #[serde(default)]
    pub reservoir_direct_atmosphere: bool,
    /// Diversion downstream target reach index (None = diverts out of watershed domain).
    pub diversion_target_reach: Option<usize>,
    /// Flow threshold above which diversion begins in m³/s.
    pub diversion_threshold_m3_s: f64,
    /// Fraction of excess flow diverted [0, 1].
    pub diversion_fraction: f64,
    /// Maximum diversion capacity rate in m³/s.
    pub diversion_max_m3_s: f64,
}

impl Default for ReachParams {
    fn default() -> Self {
        Self {
            length_m: 5_000.0,
            slope: 0.001,
            manning_n: 0.035,
            bottom_width_m: 10.0,
            side_slope: 1.0,
            bed_elevation_m: 485.0,
            bed_conductance_m2_s: 0.05,
            connected_aquifer_idx: None,
            unit_hydrograph_weights: vec![0.5, 0.3, 0.2],
            lag_steps: 1,
            routing_override: None,
            muskingum_k_hours: 2.0,
            muskingum_x: 0.2,
            reservoir_area_m2: 100_000.0,
            weir_coeff: 1.7,
            weir_length_m: 10.0,
            weir_crest_elev_m: 490.0,
            orifice_coeff: 0.6,
            orifice_area_m2: 1.0,
            orifice_center_elev_m: 486.0,
            reservoir_storage_table_m3: Vec::new(),
            reservoir_outflow_table_m3_s: Vec::new(),
            reservoir_min_release_m3_s: 0.0,
            reservoir_max_release_m3_s: 0.0,
            reservoir_target_storage_m3: Vec::new(),
            reservoir_direct_atmosphere: false,
            diversion_target_reach: None,
            diversion_threshold_m3_s: 0.0,
            diversion_fraction: 0.0,
            diversion_max_m3_s: 0.0,
        }
    }
}

/// Channel reach dynamic state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReachState {
    /// Water stored in the channel reach in m³.
    pub storage_m3: f64,
    /// Previous timestep outflow discharge in m³/s.
    pub outflow_m3_s: f64,
    /// Historical upstream inflows for convolution/lag routing in m³/s.
    pub inflow_history_m3_s: Vec<f64>,
}

impl Default for ReachState {
    fn default() -> Self {
        Self {
            storage_m3: 10_000.0,
            outflow_m3_s: 1.0,
            inflow_history_m3_s: vec![1.0; 10],
        }
    }
}

/// Stream reach routing fluxes over a timestep.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReachFluxes {
    /// Upstream inflow in m³/s.
    pub upstream_inflow_m3_s: f64,
    /// Lateral runoff and baseflow inflow from contributing HRUs in m³/s.
    pub lateral_inflow_m3_s: f64,
    /// Bi-directional stream-aquifer exchange in m³/s (positive = gaining stream; negative = losing stream).
    pub stream_aquifer_exchange_m3_s: f64,
    /// Outflow discharge from the reach downstream in m³/s.
    pub outflow_m3_s: f64,
    /// Diverted flow extracted from the reach in m³/s.
    pub diverted_outflow_m3_s: f64,
}

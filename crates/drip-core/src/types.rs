use serde::{Deserialize, Serialize};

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
    /// Canopy drainage exponential decay rate (Rutter model) or drain rate in 1/s.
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
    pub soil_layer_thickness_m: Vec<f64>,
    /// Saturated soil porosity per layer [m³/m³].
    pub soil_porosity: Vec<f64>,
    /// Field capacity per layer [m³/m³].
    pub soil_field_capacity: Vec<f64>,
    /// Permanent wilting point per layer [m³/m³].
    pub soil_wilting_point: Vec<f64>,
    /// Residual soil moisture per layer [m³/m³].
    pub soil_residual_moisture: Vec<f64>,
    /// Saturated hydraulic conductivity per layer in m/s.
    pub soil_ksat_m_s: Vec<f64>,
    /// Brooks-Corey pore size distribution index lambda per layer.
    pub soil_brooks_corey_lambda: Vec<f64>,
    /// Van Genuchten n parameter per layer.
    pub soil_van_genuchten_n: Vec<f64>,
    /// Van Genuchten alpha parameter (1/m) per layer.
    pub soil_van_genuchten_alpha: Vec<f64>,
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
            soil_layer_thickness_m: vec![0.1, 0.4, 1.0],
            soil_porosity: vec![0.45, 0.43, 0.40],
            soil_field_capacity: vec![0.30, 0.28, 0.26],
            soil_wilting_point: vec![0.15, 0.14, 0.12],
            soil_residual_moisture: vec![0.05, 0.05, 0.04],
            soil_ksat_m_s: vec![1.5e-5, 8.0e-6, 4.0e-6],
            soil_brooks_corey_lambda: vec![0.25, 0.25, 0.25],
            soil_van_genuchten_n: vec![1.5, 1.45, 1.4],
            soil_van_genuchten_alpha: vec![2.0, 1.8, 1.5],
            arno_d1: 15.0,
            arno_d2: 0.6,
            arno_d3: 1.0,
            arno_d4: 2.0,
            topmodel_ln_te: 3.0,
            topmodel_m: 0.03,
            topmodel_ti_mean: 8.5,
            linear_interflow_k: 0.05,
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
    pub soil_moisture_fraction: Vec<f64>,
}

impl Default for HruState {
    fn default() -> Self {
        Self {
            canopy_storage_mm: 0.0,
            swe_mm: 0.0,
            snow_liquid_mm: 0.0,
            snow_temp_c: 0.0,
            snow_albedo: 0.80,
            soil_moisture_fraction: vec![0.25, 0.25, 0.25],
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
    pub percolation_mm: Vec<f64>,
    pub interflow_mm: f64,
    pub deep_recharge_mm: f64,
    pub water_balance_error_mm: f64,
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
}

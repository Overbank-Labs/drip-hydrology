use crate::types::{AquiferParams, HruParams, ReachParams};
use serde::{Deserialize, Serialize};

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
pub struct ModelCatalog {
    pub physics_stages: Vec<PhysicsOptionMeta>,
    pub hru_parameters: Vec<ParameterMeta>,
    pub aquifer_parameters: Vec<ParameterMeta>,
    pub reach_parameters: Vec<ParameterMeta>,
}

pub fn get_model_catalog() -> ModelCatalog {
    ModelCatalog {
        physics_stages: vec![
            PhysicsOptionMeta {
                stage: "rain_snow".to_string(),
                options: vec!["threshold".to_string(), "linear_ramp".to_string(), "wet_bulb".to_string()],
                default_option: "threshold".to_string(),
                description: "Partitioning of total precipitation into liquid rain and solid snowfall.".to_string(),
            },
            PhysicsOptionMeta {
                stage: "canopy".to_string(),
                options: vec!["bucket".to_string(), "rutter".to_string()],
                default_option: "bucket".to_string(),
                description: "Vegetation canopy interception storage and throughfall drainage.".to_string(),
            },
            PhysicsOptionMeta {
                stage: "snow".to_string(),
                options: vec!["temp_index".to_string(), "temp_index_rad".to_string(), "energy_balance_2layer".to_string()],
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
                options: vec!["vic_variable_infiltration".to_string(), "green_ampt".to_string(), "curve_number".to_string(), "richards_1d_finite_vol".to_string()],
                default_option: "vic_variable_infiltration".to_string(),
                description: "Partitioning of ground surface liquid water into infiltration and fast surface runoff.".to_string(),
            },
            PhysicsOptionMeta {
                stage: "percolation".to_string(),
                options: vec!["brooks_corey".to_string(), "van_genuchten".to_string(), "linear_bucket".to_string()],
                default_option: "brooks_corey".to_string(),
                description: "Multi-layer vertical soil unsaturated moisture redistribution and deep recharge.".to_string(),
            },
            PhysicsOptionMeta {
                stage: "baseflow".to_string(),
                options: vec!["arno".to_string(), "topmodel".to_string(), "linear_reservoir".to_string(), "power_law".to_string()],
                default_option: "arno".to_string(),
                description: "Vadose zone interflow and bottom soil layer drainage into river channel.".to_string(),
            },
            PhysicsOptionMeta {
                stage: "groundwater".to_string(),
                options: vec!["passive".to_string(), "linear_reservoir".to_string(), "nonlinear_power_law".to_string(), "unconfined_water_table".to_string(), "karst_dual_porosity".to_string()],
                default_option: "unconfined_water_table".to_string(),
                description: "Subsurface groundwater aquifer storage, water table depth, and capillary rise.".to_string(),
            },
            PhysicsOptionMeta {
                stage: "lateral_gw".to_string(),
                options: vec!["isolated".to_string(), "darcy_network".to_string()],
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
                options: vec!["muskingum_cunge".to_string(), "impulse_response".to_string(), "kinematic_wave".to_string(), "lumped_lag".to_string()],
                default_option: "muskingum_cunge".to_string(),
                description: "Channel streamflow routing through the river network DAG.".to_string(),
            },
        ],
        hru_parameters: vec![
            ParameterMeta {
                name: "area_m2".to_string(),
                component: "hru".to_string(),
                description: "Surface plan area of the HRU".to_string(),
                unit: "m²".to_string(),
                min: 1.0,
                max: 1e10,
                default: 1_000_000.0,
            },
            ParameterMeta {
                name: "canopy_max_storage_mm".to_string(),
                component: "canopy".to_string(),
                description: "Maximum water storage capacity of the vegetation canopy".to_string(),
                unit: "mm".to_string(),
                min: 0.0,
                max: 20.0,
                default: 2.0,
            },
            ParameterMeta {
                name: "snow_t_thresh_c".to_string(),
                component: "snow".to_string(),
                description: "Threshold temperature for rain/snow separation".to_string(),
                unit: "°C".to_string(),
                min: -5.0,
                max: 5.0,
                default: 0.5,
            },
            ParameterMeta {
                name: "snow_melt_factor_mm_c_d".to_string(),
                component: "snow".to_string(),
                description: "Degree-day snowmelt factor".to_string(),
                unit: "mm/(°C·day)".to_string(),
                min: 0.5,
                max: 15.0,
                default: 3.5,
            },
            ParameterMeta {
                name: "vic_b_infilt".to_string(),
                component: "infiltration".to_string(),
                description: "VIC variable infiltration curve shape exponent; higher values yield more surface runoff".to_string(),
                unit: "dimensionless".to_string(),
                min: 0.001,
                max: 1.5,
                default: 0.2,
            },
            ParameterMeta {
                name: "scs_curve_number".to_string(),
                component: "infiltration".to_string(),
                description: "SCS runoff curve number for continuous event infiltration".to_string(),
                unit: "dimensionless".to_string(),
                min: 30.0,
                max: 98.0,
                default: 75.0,
            },
        ],
        aquifer_parameters: vec![
            ParameterMeta {
                name: "specific_yield".to_string(),
                component: "groundwater".to_string(),
                description: "Drainable porosity of the unconfined aquifer".to_string(),
                unit: "m³/m³".to_string(),
                min: 0.01,
                max: 0.45,
                default: 0.15,
            },
            ParameterMeta {
                name: "baseflow_k".to_string(),
                component: "groundwater".to_string(),
                description: "Linear groundwater reservoir recession rate".to_string(),
                unit: "1/day".to_string(),
                min: 0.0001,
                max: 1.0,
                default: 0.02,
            },
        ],
        reach_parameters: vec![
            ParameterMeta {
                name: "manning_n".to_string(),
                component: "routing".to_string(),
                description: "Manning channel roughness coefficient".to_string(),
                unit: "s/m^(1/3)".to_string(),
                min: 0.015,
                max: 0.20,
                default: 0.035,
            },
            ParameterMeta {
                name: "slope".to_string(),
                component: "routing".to_string(),
                description: "Channel longitudinal bed slope".to_string(),
                unit: "m/m".to_string(),
                min: 1e-5,
                max: 0.20,
                default: 0.001,
            },
        ],
    }
}

/// Validate parameters against physical laws.
pub fn validate_params(
    hru: &HruParams,
    aquifer: &AquiferParams,
    reach: &ReachParams,
) -> Result<(), String> {
    if hru.area_m2 <= 0.0 {
        return Err("HRU area_m2 must be positive".to_string());
    }
    if hru.soil_layer_thickness_m.is_empty() {
        return Err("HRU must have at least one soil layer".to_string());
    }

    let n = hru.soil_layer_thickness_m.len();
    for i in 0..n {
        let thick = hru.soil_layer_thickness_m[i];
        if thick <= 0.0 {
            return Err(format!("Soil layer {i} thickness must be positive"));
        }
        let phi = hru.soil_porosity.get(i).copied().unwrap_or(0.40);
        let fc = hru.soil_field_capacity.get(i).copied().unwrap_or(0.25);
        let wp = hru.soil_wilting_point.get(i).copied().unwrap_or(0.15);
        let res = hru.soil_residual_moisture.get(i).copied().unwrap_or(0.05);

        if !(res <= wp && wp <= fc && fc <= phi) {
            return Err(format!(
                "Soil moisture constraints violated in layer {i}: expected residual({res}) <= wilting({wp}) <= field_capacity({fc}) <= porosity({phi})"
            ));
        }
    }

    if aquifer.specific_yield <= 0.0 || aquifer.specific_yield >= 1.0 {
        return Err("Aquifer specific_yield must be between 0 and 1".to_string());
    }

    if reach.length_m <= 0.0 || reach.slope <= 0.0 || reach.bottom_width_m <= 0.0 {
        return Err("Reach geometry (length, slope, bottom_width) must be strictly positive".to_string());
    }

    Ok(())
}

/// Export full catalog as JSON string.
pub fn export_catalog_json() -> String {
    let cat = get_model_catalog();
    serde_json::to_string_pretty(&cat).unwrap_or_else(|_| "{}".to_string())
}

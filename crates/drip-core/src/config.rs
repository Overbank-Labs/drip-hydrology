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

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RainSnowOption {
    Threshold,
    LinearRamp,
    WetBulb,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CanopyOption {
    Bucket,
    Rutter,
    Gash,
    #[serde(rename = "modified_rutter")]
    ModifiedRutter,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SnowOption {
    TempIndex,
    TempIndexRad,
    #[serde(rename = "energy_balance_2layer")]
    EnergyBalance2Layer,
    #[serde(rename = "hbv_snow")]
    HbvSnow,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EtOption {
    PenmanMonteith,
    PriestleyTaylor,
    Hargreaves,
    Passthrough,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InfiltrationOption {
    VicVariableInfiltration,
    GreenAmpt,
    #[serde(rename = "richards_1d_finite_vol")]
    Richards1DFiniteVol,
    CurveNumber,
    InitialConstant,
    #[serde(rename = "noah_mp_schaake")]
    NoahMpSchaake,
    #[serde(rename = "swat_curve_number")]
    SwatCurveNumber,
    #[serde(rename = "topmodel_saturation")]
    TopmodelSaturation,
    #[serde(rename = "hbv_beta")]
    HbvBeta,
    #[serde(rename = "wflow_sbm")]
    WflowSbm,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PercolationOption {
    BrooksCorey,
    VanGenuchten,
    LinearBucket,
    #[serde(rename = "swat_storage_routing")]
    SwatStorageRouting,
    #[serde(rename = "wflow_sbm")]
    WflowSbm,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BaseflowOption {
    Arno,
    Topmodel,
    LinearReservoir,
    PowerLaw,
    #[serde(rename = "wflow_sbm")]
    WflowSbm,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GroundwaterOption {
    Passive,
    LinearReservoir,
    NonlinearPowerLaw,
    UnconfinedWaterTable,
    KarstDualPorosity,
    #[serde(rename = "wflow_sbm")]
    WflowSbm,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LateralGwOption {
    Isolated,
    TopographicBoussinesq,
    DarcyNetwork,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamAquiferOption {
    OneWayGaining,
    RiverbedConductance,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransformOption {
    Passthrough,
    #[serde(rename = "scs_unit_hydrograph")]
    ScsUnitHydrograph,
    #[serde(rename = "clark_unit_hydrograph")]
    ClarkUnitHydrograph,
    #[serde(rename = "custom_unit_hydrograph")]
    CustomUnitHydrograph,
    #[serde(rename = "swat_surface_lag")]
    SwatSurfaceLag,
    #[serde(rename = "kinematic_wave")]
    KinematicWave,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelPreset {
    #[serde(rename = "hec_hms")]
    HecHms,
    Vic,
    #[serde(rename = "wrf_hydro")]
    WrfHydro,
    Swat,
    Topmodel,
    Hbv,
    #[serde(rename = "wflow_sbm")]
    WflowSbm,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoutingOption {
    ImpulseResponse,
    MuskingumCunge,
    KinematicWave,
    LumpedLag,
    Muskingum,
    #[serde(rename = "level_pool_reservoir")]
    LevelPoolReservoir,
}

/// Complete physics and time configuration for the drip model simulation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ModelConfig {
    pub rain_snow: RainSnowOption,
    pub canopy: CanopyOption,
    pub snow: SnowOption,
    pub et: EtOption,
    pub infiltration: InfiltrationOption,
    pub percolation: PercolationOption,
    pub baseflow: BaseflowOption,
    pub transform: TransformOption,
    pub groundwater: GroundwaterOption,
    pub lateral_gw: LateralGwOption,
    pub stream_aquifer: StreamAquiferOption,
    pub routing: RoutingOption,
    /// Timestep length in seconds (e.g. 3600.0 for hourly, 86400.0 for daily).
    pub dt_seconds: f64,
}

impl ModelConfig {
    /// Return the standardized physics stage configuration for a classic hydrological model.
    pub fn from_preset(preset: ModelPreset) -> Self {
        match preset {
            ModelPreset::HecHms => Self {
                rain_snow: RainSnowOption::Threshold,
                canopy: CanopyOption::Bucket,
                snow: SnowOption::TempIndex,
                et: EtOption::Hargreaves,
                infiltration: InfiltrationOption::CurveNumber,
                percolation: PercolationOption::LinearBucket,
                baseflow: BaseflowOption::LinearReservoir,
                transform: TransformOption::ScsUnitHydrograph,
                groundwater: GroundwaterOption::LinearReservoir,
                lateral_gw: LateralGwOption::Isolated,
                stream_aquifer: StreamAquiferOption::OneWayGaining,
                routing: RoutingOption::Muskingum,
                dt_seconds: 3600.0,
            },
            ModelPreset::Vic => Self {
                rain_snow: RainSnowOption::LinearRamp,
                canopy: CanopyOption::Bucket,
                snow: SnowOption::EnergyBalance2Layer,
                et: EtOption::PenmanMonteith,
                infiltration: InfiltrationOption::VicVariableInfiltration,
                percolation: PercolationOption::BrooksCorey,
                baseflow: BaseflowOption::Arno,
                transform: TransformOption::Passthrough,
                groundwater: GroundwaterOption::LinearReservoir,
                lateral_gw: LateralGwOption::Isolated,
                stream_aquifer: StreamAquiferOption::OneWayGaining,
                routing: RoutingOption::MuskingumCunge,
                dt_seconds: 86400.0,
            },
            ModelPreset::WrfHydro => Self {
                rain_snow: RainSnowOption::WetBulb,
                canopy: CanopyOption::Rutter,
                snow: SnowOption::EnergyBalance2Layer,
                et: EtOption::PenmanMonteith,
                infiltration: InfiltrationOption::NoahMpSchaake,
                percolation: PercolationOption::BrooksCorey,
                baseflow: BaseflowOption::PowerLaw,
                transform: TransformOption::ClarkUnitHydrograph,
                groundwater: GroundwaterOption::NonlinearPowerLaw,
                lateral_gw: LateralGwOption::DarcyNetwork,
                stream_aquifer: StreamAquiferOption::RiverbedConductance,
                routing: RoutingOption::MuskingumCunge,
                dt_seconds: 3600.0,
            },
            ModelPreset::Swat => Self {
                rain_snow: RainSnowOption::Threshold,
                canopy: CanopyOption::Bucket,
                snow: SnowOption::TempIndex,
                et: EtOption::PenmanMonteith,
                infiltration: InfiltrationOption::SwatCurveNumber,
                percolation: PercolationOption::SwatStorageRouting,
                baseflow: BaseflowOption::LinearReservoir,
                transform: TransformOption::SwatSurfaceLag,
                groundwater: GroundwaterOption::LinearReservoir,
                lateral_gw: LateralGwOption::Isolated,
                stream_aquifer: StreamAquiferOption::OneWayGaining,
                routing: RoutingOption::Muskingum,
                dt_seconds: 86400.0,
            },
            ModelPreset::Topmodel => Self {
                rain_snow: RainSnowOption::Threshold,
                canopy: CanopyOption::Bucket,
                snow: SnowOption::TempIndex,
                et: EtOption::PriestleyTaylor,
                infiltration: InfiltrationOption::TopmodelSaturation,
                percolation: PercolationOption::BrooksCorey,
                baseflow: BaseflowOption::Topmodel,
                transform: TransformOption::Passthrough,
                groundwater: GroundwaterOption::Passive,
                lateral_gw: LateralGwOption::Isolated,
                stream_aquifer: StreamAquiferOption::OneWayGaining,
                routing: RoutingOption::KinematicWave,
                dt_seconds: 86400.0,
            },
            ModelPreset::Hbv => Self {
                rain_snow: RainSnowOption::Threshold,
                canopy: CanopyOption::Bucket,
                snow: SnowOption::TempIndex,
                et: EtOption::Hargreaves,
                infiltration: InfiltrationOption::HbvBeta,
                percolation: PercolationOption::LinearBucket,
                baseflow: BaseflowOption::PowerLaw,
                transform: TransformOption::Passthrough,
                groundwater: GroundwaterOption::LinearReservoir,
                lateral_gw: LateralGwOption::Isolated,
                stream_aquifer: StreamAquiferOption::OneWayGaining,
                routing: RoutingOption::ImpulseResponse,
                dt_seconds: 86400.0,
            },
            ModelPreset::WflowSbm => Self {
                rain_snow: RainSnowOption::LinearRamp,
                canopy: CanopyOption::Gash,
                snow: SnowOption::HbvSnow,
                et: EtOption::PenmanMonteith,
                infiltration: InfiltrationOption::WflowSbm,
                percolation: PercolationOption::WflowSbm,
                baseflow: BaseflowOption::WflowSbm,
                transform: TransformOption::KinematicWave,
                groundwater: GroundwaterOption::WflowSbm,
                lateral_gw: LateralGwOption::Isolated,
                stream_aquifer: StreamAquiferOption::OneWayGaining,
                routing: RoutingOption::KinematicWave,
                dt_seconds: 86400.0,
            },
        }
    }
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            rain_snow: RainSnowOption::Threshold,
            canopy: CanopyOption::Bucket,
            snow: SnowOption::TempIndex,
            et: EtOption::PenmanMonteith,
            infiltration: InfiltrationOption::VicVariableInfiltration,
            percolation: PercolationOption::BrooksCorey,
            baseflow: BaseflowOption::Arno,
            transform: TransformOption::Passthrough,
            groundwater: GroundwaterOption::UnconfinedWaterTable,
            lateral_gw: LateralGwOption::Isolated,
            stream_aquifer: StreamAquiferOption::OneWayGaining,
            routing: RoutingOption::MuskingumCunge,
            dt_seconds: 86400.0,
        }
    }
}

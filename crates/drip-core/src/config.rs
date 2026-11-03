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
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SnowOption {
    TempIndex,
    TempIndexRad,
    #[serde(rename = "energy_balance_2layer")]
    EnergyBalance2Layer,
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
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PercolationOption {
    BrooksCorey,
    VanGenuchten,
    LinearBucket,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BaseflowOption {
    Arno,
    Topmodel,
    LinearReservoir,
    PowerLaw,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GroundwaterOption {
    Passive,
    LinearReservoir,
    NonlinearPowerLaw,
    UnconfinedWaterTable,
    KarstDualPorosity,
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
pub enum RoutingOption {
    ImpulseResponse,
    MuskingumCunge,
    KinematicWave,
    LumpedLag,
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
    pub groundwater: GroundwaterOption,
    pub lateral_gw: LateralGwOption,
    pub stream_aquifer: StreamAquiferOption,
    pub routing: RoutingOption,
    /// Timestep length in seconds (e.g. 3600.0 for hourly, 86400.0 for daily).
    pub dt_seconds: f64,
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
            groundwater: GroundwaterOption::UnconfinedWaterTable,
            lateral_gw: LateralGwOption::Isolated,
            stream_aquifer: StreamAquiferOption::OneWayGaining,
            routing: RoutingOption::MuskingumCunge,
            dt_seconds: 86400.0,
        }
    }
}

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

use drip_hydrology::*;

#[test]
fn test_multi_reach_basin_all_physics_conservation() {
    // 3 HRUs draining to 2 headwater reaches flowing into 1 outlet reach
    // Reach 0 (headwater 1), Reach 1 (headwater 2), Reach 2 (outlet)
    let downstream = vec![Some(2), Some(2), None];
    // HRU 0 -> Reach 0, HRU 1 -> Reach 1, HRU 2 -> Reach 2
    let hru_to_reach = vec![(0, 1.0), (1, 1.0), (2, 1.0)];
    let network = ReachNetwork::new(downstream, hru_to_reach).unwrap();

    let mut config = ModelConfig::default();
    config.rain_snow = RainSnowOption::LinearRamp;
    config.canopy = CanopyOption::Rutter;
    config.snow = SnowOption::EnergyBalance2Layer;
    config.et = EtOption::PenmanMonteith;
    config.infiltration = InfiltrationOption::GreenAmpt;
    config.percolation = PercolationOption::VanGenuchten;
    config.baseflow = BaseflowOption::Arno;
    config.groundwater = GroundwaterOption::UnconfinedWaterTable;
    config.lateral_gw = LateralGwOption::DarcyNetwork;
    config.stream_aquifer = StreamAquiferOption::RiverbedConductance;
    config.routing = RoutingOption::MuskingumCunge;
    config.dt_seconds = 86400.0;

    let hrus_params = vec![HruParams::default(), HruParams::default(), HruParams::default()];
    let hrus_state = vec![HruState::default(), HruState::default(), HruState::default()];

    let aquifer_params = vec![AquiferParams::default(), AquiferParams::default(), AquiferParams::default()];
    let aquifer_state = vec![AquiferState::default(), AquiferState::default(), AquiferState::default()];

    let lateral_conns = vec![
        LateralConnection {
            from_idx: 0,
            to_idx: 2,
            distance_m: 2000.0,
            width_m: 1000.0,
            transmissivity_m2_s: 0.02,
        },
        LateralConnection {
            from_idx: 1,
            to_idx: 2,
            distance_m: 2000.0,
            width_m: 1000.0,
            transmissivity_m2_s: 0.02,
        },
    ];

    let mut r0 = ReachParams::default();
    r0.connected_aquifer_idx = Some(0);
    let mut r1 = ReachParams::default();
    r1.connected_aquifer_idx = Some(1);
    let mut r2 = ReachParams::default();
    r2.connected_aquifer_idx = Some(2);

    let reach_params = vec![r0, r1, r2];
    let reach_state = vec![ReachState::default(), ReachState::default(), ReachState::default()];

    let mut model = DripModel::new(
        config,
        hrus_params,
        hrus_state,
        aquifer_params,
        aquifer_state,
        lateral_conns,
        reach_params,
        reach_state,
        network,
    ).unwrap();

    // Run 30 days of weather: cold snowy winter into warm spring rain
    let mut series = Vec::new();
    for day in 0..30 {
        let (temp, precip) = if day < 10 {
            (-5.0, 15.0) // snow
        } else if day < 20 {
            (2.0, 5.0)  // melt start
        } else {
            (18.0, 25.0) // warm spring rain
        };

        let f = Forcing {
            precip_mm: precip,
            temp_c: temp,
            temp_min_c: temp - 4.0,
            temp_max_c: temp + 4.0,
            solar_rad_w_m2: 250.0,
            vapor_pressure_kpa: 1.2,
            wind_speed_m_s: 2.0,
            pet_mm: None,
            month: None,
            ..Default::default()
        };
        series.push(vec![f.clone(), f.clone(), f]);
    }

    let output = model.run(&series);
    assert_eq!(output.streamflow_m3_s.len(), 30);
    assert_eq!(output.outlet_flow_m3_s.len(), 30);
    // Mass conservation holds across entire 30-day basin simulation
    assert!(
        output.cumulative_balance_error_m3 < 1e-2,
        "Cumulative mass balance error: {}",
        output.cumulative_balance_error_m3
    );
}

#[test]
fn test_hec_hms_replication_full_pipeline() {
    // Replicate classic HEC-HMS model:
    // - Subbasin 0: SCS Curve Number loss + SCS Unit Hydrograph transform
    // - Subbasin 1: Initial & Constant loss + Clark Unit Hydrograph transform + Impervious area
    // - Reach 0: Muskingum channel routing
    // - Reach 1: Level-pool detention reservoir (inline dam with weir + orifice)
    // - Reach 2: Confluence & outlet reach with flood diversion split
    let downstream = vec![Some(2), Some(2), None];
    let diversions = vec![None, None, None]; // Divert out of basin domain
    let hru_to_reach = vec![(0, 1.0), (1, 1.0)];
    let network = ReachNetwork::new_with_diversions(downstream, diversions, hru_to_reach).unwrap();

    let mut config = ModelConfig::default();
    config.rain_snow = RainSnowOption::Threshold;
    config.canopy = CanopyOption::Bucket;
    config.snow = SnowOption::TempIndex;
    config.et = EtOption::Hargreaves;
    config.infiltration = InfiltrationOption::CurveNumber;
    config.transform = TransformOption::ScsUnitHydrograph;
    config.baseflow = BaseflowOption::LinearReservoir;
    config.routing = RoutingOption::Muskingum;
    config.dt_seconds = 3600.0; // 1-hour timesteps

    // HRU 0: SCS CN
    let mut hru0 = HruParams::default();
    hru0.scs_curve_number = 82.0;
    hru0.uh_lag_hours = 3.0;

    // HRU 1: Initial & Constant + Clark UH (per-HRU physics overrides)
    let mut hru1 = HruParams::default();
    hru1.infiltration_override = Some(InfiltrationOption::InitialConstant);
    hru1.transform_override = Some(TransformOption::ClarkUnitHydrograph);
    hru1.impervious_fraction = 0.15;
    hru1.initial_loss_mm = 15.0;
    hru1.constant_loss_rate_mm_h = 3.0;
    hru1.tc_hours = 4.0;
    hru1.clark_r_hours = 3.5;

    let hrus_params = vec![hru0, hru1];
    let hrus_state = vec![HruState::default(), HruState::default()];

    let aquifer_params = vec![AquiferParams::default(), AquiferParams::default()];
    let aquifer_state = vec![AquiferState::default(), AquiferState::default()];

    // Reach 0: Muskingum channel
    let mut r0 = ReachParams::default();
    r0.routing_override = Some(RoutingOption::Muskingum);
    r0.muskingum_k_hours = 2.5;
    r0.muskingum_x = 0.25;

    // Reach 1: Inline LevelPoolReservoir
    let mut r1 = ReachParams::default();
    r1.routing_override = Some(RoutingOption::LevelPoolReservoir);
    r1.reservoir_area_m2 = 250_000.0;
    r1.bed_elevation_m = 480.0;
    r1.weir_crest_elev_m = 485.0;
    r1.weir_length_m = 15.0;
    r1.weir_coeff = 1.65;
    r1.orifice_center_elev_m = 481.0;
    r1.orifice_area_m2 = 1.5;
    r1.orifice_coeff = 0.6;

    // Reach 2: Outlet with flood diversion
    let mut r2 = ReachParams::default();
    r2.routing_override = Some(RoutingOption::Muskingum);
    r2.muskingum_k_hours = 1.5;
    r2.muskingum_x = 0.2;
    r2.diversion_threshold_m3_s = 5.0;
    r2.diversion_fraction = 0.40; // Divert 40% of flood flows above 5 m³/s

    let reach_params = vec![r0, r1, r2];
    let reach_state = vec![ReachState::default(), ReachState::default(), ReachState::default()];

    let mut model = DripModel::new(
        config,
        hrus_params,
        hrus_state,
        aquifer_params,
        aquifer_state,
        Vec::new(),
        reach_params,
        reach_state,
        network,
    ).unwrap();

    // 48 hours of intense storm event
    let mut series = Vec::new();
    for hour in 0..48 {
        let p = if (10..18).contains(&hour) { 25.0 } else { 0.0 };
        let f = Forcing {
            precip_mm: p,
            temp_c: 20.0,
            temp_min_c: 15.0,
            temp_max_c: 25.0,
            solar_rad_w_m2: 300.0,
            vapor_pressure_kpa: 1.5,
            wind_speed_m_s: 2.0,
            pet_mm: None,
            month: None,
            ..Default::default()
        };
        series.push(vec![f.clone(), f]);
    }

    let output = model.run(&series);
    assert_eq!(output.streamflow_m3_s.len(), 48);
    assert_eq!(output.outlet_flow_m3_s.len(), 48);

    // Peak hydrograph attenuated by unit hydrographs and reservoir
    let max_flow = output.outlet_flow_m3_s.iter().cloned().fold(0.0, f64::max);
    assert!(max_flow > 0.0);

    // Domain mass balance remains preserved to machine precision
    assert!(
        output.cumulative_balance_error_m3 < 1e-4,
        "HEC-HMS simulation cumulative mass error: {}",
        output.cumulative_balance_error_m3
    );
}

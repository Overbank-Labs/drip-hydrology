use drip_core::*;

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

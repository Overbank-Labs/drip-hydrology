import numpy as np
import pytest
import drip
from drip.ai import design_model, diagnose, calculate_signatures


def test_model_config_initialization():
    cfg = drip.ModelConfig(
        snow="energy_balance_2layer",
        infiltration="green_ampt",
        groundwater="karst_dual_porosity",
        stream_aquifer="riverbed_conductance",
        routing="kinematic_wave",
        dt_seconds=3600.0,
    )
    d = cfg.to_dict()
    assert d["snow"] == "energy_balance_2layer"
    assert d["infiltration"] == "green_ampt"
    assert d["groundwater"] == "karst_dual_porosity"
    assert d["dt_seconds"] == 3600.0


def test_single_step_conservation():
    model = drip.Model()
    out = model.step(precip_mm=25.0, temp_c=10.0, solar_rad=300.0)
    assert "outlet_streamflow_m3_s" in out
    assert out["outlet_streamflow_m3_s"] > 0.0
    assert out["mass_balance_error_m3"] < 1e-6


def test_batch_numpy_run():
    model = drip.Model()
    p = np.array([0.0, 15.0, 30.0, 5.0, 0.0], dtype=np.float64)
    t = np.array([2.0, 1.0, 4.0, 8.0, 12.0], dtype=np.float64)

    results = model.run(p, t)
    q = results["streamflow_m3_s"]
    assert len(q) == 5
    assert np.all(q >= 0.0)
    assert results["cumulative_balance_error_m3"] < 1e-4


def test_ai_design_model():
    cfg, rationale = design_model("High alpine mountain headwater basin with snowpack and steep rocky gorges")
    d = cfg.to_dict()
    assert d["snow"] == "energy_balance_2layer"
    assert "snow=energy_balance_2layer" in rationale

    cfg_karst, _ = design_model("Karst limestone spring system with losing stream reaches in fractured dolomite")
    d_karst = cfg_karst.to_dict()
    assert d_karst["groundwater"] == "karst_dual_porosity"
    assert d_karst["stream_aquifer"] == "riverbed_conductance"


def test_diagnostics():
    obs = np.array([10.0, 20.0, 30.0, 15.0, 5.0])
    sim = np.array([9.5, 19.0, 31.0, 16.0, 5.5])

    diag = diagnose(sim, obs)
    assert diag["metrics"]["kge"] > 0.90
    assert diag["metrics"]["nse"] > 0.90
    assert len(diag["diagnostic_notes"]) > 0


def test_schema_export():
    s = drip.schema()
    assert "physics_stages" in s
    assert "hru_parameters" in s
    assert "vic_variable_infiltration" in s


def test_calibration_loop():
    # Synthetic target with known parameters
    model = drip.Model()
    p = np.array([0.0, 10.0, 25.0, 5.0, 0.0, 15.0, 2.0, 0.0])
    t = np.array([15.0, 14.0, 12.0, 13.0, 16.0, 14.0, 15.0, 17.0])

    # Generate synthetic observations
    model.set_param("canopy_max_storage_mm", 4.0)
    model.set_param("vic_b_infilt", 0.15)
    truth = model.run(p, t)["streamflow_m3_s"]

    # Start from wrong initial guess
    model.reset()
    model.set_param("canopy_max_storage_mm", 1.0)
    model.set_param("vic_b_infilt", 0.5)

    best_params, eval_res = drip.calibrate(
        model=model,
        precip_mm=p,
        temp_c=t,
        observed_flow=truth,
        parameter_bounds={
            "canopy_max_storage_mm": (1.0, 6.0),
            "vic_b_infilt": (0.05, 0.40),
        },
        max_evals=40,
        metric="kge",
        seed=1,
    )

    assert eval_res["metrics"]["kge"] > 0.85
    assert "canopy_max_storage_mm" in best_params


def test_distributed_model_routing():
    config = drip.ModelConfig(routing="muskingum_cunge")

    subbasins = [
        {"name": "Trib 1", "area_km2": 50.0, "reach_idx": 0},
        {"name": "Trib 2", "area_km2": 40.0, "reach_idx": 1},
        {"name": "Outlet Basin", "area_km2": 60.0, "reach_idx": 2},
    ]
    reaches = [
        {"reach_idx": 0, "downstream": 2, "length_km": 10.0, "width_m": 12.0, "slope": 0.002},
        {"reach_idx": 1, "downstream": 2, "length_km": 8.0, "width_m": 10.0, "slope": 0.0025},
        {"reach_idx": 2, "downstream": None, "length_km": 15.0, "width_m": 25.0, "slope": 0.001},
    ]

    model = drip.create_distributed_model(config, subbasins, reaches)

    p = np.array([0.0, 20.0, 40.0, 5.0, 0.0, 0.0])
    t = np.array([10.0, 12.0, 11.0, 14.0, 15.0, 16.0])

    res = model.run(p, t)
    assert "streamflow_m3_s" in res
    assert "reach_streamflow_m3_s" in res
    assert res["reach_streamflow_m3_s"].shape == (6, 3)
    # Outlet flow at reach 2 must equal streamflow_m3_s
    assert np.allclose(res["streamflow_m3_s"], res["reach_streamflow_m3_s"][:, 2])
    assert res["cumulative_balance_error_m3"] < 1e-4


def test_neural_trainer():
    # 2 subbasins, 2 reaches
    areas = [500000.0, 500000.0]
    sub_to_reach = [0, 1]
    downstreams = [1, None]
    in_features = 3
    bounds_min = [2.0, 0.05, 0.2, 0.3, 0.01, 0.10, 0.05, 0.0005]
    bounds_max = [15.0, 0.70, 2.0, 0.98, 0.15, 0.95, 0.50, 0.015]

    trainer = drip.NeuralTrainer(
        subbasin_areas_m2=areas,
        subbasin_to_reach=sub_to_reach,
        downstream_reaches=downstreams,
        in_features=in_features,
        bounds_min=bounds_min,
        bounds_max=bounds_max,
    )

    # 2 subbasins with 3 features each
    attrs = np.array([[1.0, 0.5, 300.0], [2.0, 0.3, 200.0]], dtype=np.float32)
    # 10 timesteps, 2 subbasins
    p = np.full((10, 2), 15.0, dtype=np.float32)
    t = np.full((10, 2), 14.0, dtype=np.float32)
    obs = np.array([5.0, 12.0, 18.0, 14.0, 8.0, 6.0, 5.0, 4.5, 4.0, 3.8], dtype=np.float32)

    params_init = trainer.predict_parameters(attrs)
    assert params_init.shape == (2, 8)
    assert np.all(params_init >= np.array(bounds_min))
    assert np.all(params_init <= np.array(bounds_max))

    history = trainer.train(
        attributes=attrs,
        precip_mm=p,
        temp_c=t,
        gauge_indices=[1],
        gauge_observations=[obs],
        gauge_weights=[1.0],
        epochs=10,
        lr=0.05,
    )
    assert len(history) == 10
    assert history[-1] < history[0]


def test_neural_trainer_modular_physics():
    config = drip.ModelConfig(
        canopy="rutter",
        infiltration="green_ampt",
        baseflow="topmodel",
        groundwater="unconfined_water_table",
        routing="kinematic_wave",
    )
    trainer = drip.NeuralTrainer(
        subbasin_areas_m2=[500000.0, 500000.0],
        subbasin_to_reach=[0, 1],
        downstream_reaches=[1, None],
        in_features=3,
        bounds_min=[2.0, 0.05, 0.2, 0.3, 0.01, 0.10, 0.05, 0.0005],
        bounds_max=[15.0, 0.70, 2.0, 0.98, 0.15, 0.95, 0.50, 0.015],
        config=config,
    )
    attrs = np.array([[1.0, 0.5, 300.0], [2.0, 0.3, 200.0]], dtype=np.float32)
    p = np.full((10, 2), 15.0, dtype=np.float32)
    t = np.full((10, 2), 14.0, dtype=np.float32)
    sim = trainer.simulate(attrs, p, t)
    assert sim.shape == (10, 2)
    assert np.all(sim >= 0.0)




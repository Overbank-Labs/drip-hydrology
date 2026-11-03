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

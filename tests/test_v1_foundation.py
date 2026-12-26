# Copyright 2026 Overbank Labs LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for v1.0 Phase 1 foundation: feature-gated diff, SimulationResult, unified set_param, module split, schema_version."""

import json
import numpy as np
import pytest

import drip
from drip.calibration import calibrate
from drip.metrics import calculate_signatures, diagnose
from drip.results import SimulationResult


def test_simulation_result_dict_and_attribute_access():
    m = drip.Model.from_preset("vic")
    step_res = m.step(12.0, 10.0)
    assert isinstance(step_res, SimulationResult)
    assert isinstance(step_res, dict)
    assert step_res.outlet_streamflow_m3_s == step_res["outlet_streamflow_m3_s"]
    assert "SimulationResult(" in repr(step_res)

    m.reset()
    p = np.array([0.0, 15.0, 25.0, 5.0])
    t = np.array([12.0, 10.0, 11.0, 14.0])
    run_res = m.run(p, t)
    assert isinstance(run_res, SimulationResult)
    np.testing.assert_array_equal(run_res.streamflow_m3_s, run_res["streamflow_m3_s"])
    assert run_res.cumulative_balance_error_m3 < 1e-4
    assert isinstance(run_res.to_dict(), dict)
    with pytest.raises(AttributeError):
        _ = run_res.nonexistent_field_xyz

    batch_res = m.run_batch([{"vic_b_infilt": 0.1}, {"vic_b_infilt": 0.4}], p, t)
    assert isinstance(batch_res, SimulationResult)
    assert batch_res.streamflow_m3_s.shape == (2, 4)


def test_unified_set_param_handles_scalar_idx_vector_1d_and_2d():
    # 1. Grid model: scalar, 1D array, 2D grid, vector param, and idx
    gm = drip.create_grid_model(shape=(3, 4), dx_m=1000.0, dy_m=1000.0, preset="vic")

    # Scalar broadcast
    gm.set_param("vic_b_infilt", 0.33)
    assert gm.get_hru_param(0, "vic_b_infilt") == pytest.approx(0.33)
    assert gm.get_hru_param(11, "vic_b_infilt") == pytest.approx(0.33)

    # Scalar with explicit idx=
    gm.set_param("vic_b_infilt", 0.44, idx=5)
    assert gm.get_hru_param(5, "vic_b_infilt") == pytest.approx(0.44)
    assert gm.get_hru_param(4, "vic_b_infilt") == pytest.approx(0.33)

    # 2D grid via set_param
    grid_vals = np.linspace(0.05, 0.50, 12).reshape(3, 4)
    gm.set_param("vic_b_infilt", grid_vals)
    assert gm.get_hru_param(0, "vic_b_infilt") == pytest.approx(grid_vals[0, 0])
    assert gm.get_hru_param(11, "vic_b_infilt") == pytest.approx(grid_vals[2, 3])

    # 1D HRU spatial array via set_param
    arr_vals = np.linspace(1.0, 4.0, 12)
    gm.set_param("canopy_max_storage_mm", arr_vals)
    assert gm.get_hru_param(0, "canopy_max_storage_mm") == pytest.approx(1.0)
    assert gm.get_hru_param(11, "canopy_max_storage_mm") == pytest.approx(4.0)

    # Vector parameter (monthly_lai has len 12, same as n_hru=12 — disambiguated cleanly by schema!)
    lai = [1.0, 1.1, 1.5, 2.2, 3.5, 4.2, 4.5, 4.0, 3.0, 2.0, 1.3, 1.0]
    gm.set_param("monthly_lai", lai, idx=0)
    gm.set_param("soil_layer_thickness_m", [0.15, 0.35, 1.20])

    # set_params accepts mixed scalars, grids, and vectors
    gm.set_params({
        "arno_d1": 18.0,
        "vic_b_infilt": grid_vals,
        "monthly_albedo": [0.15] * 12,
    })
    assert gm.get_hru_param(0, "arno_d1") == pytest.approx(18.0)


def test_metrics_and_calibration_module_split_and_compat():
    obs = np.array([1.0, 2.5, 5.0, 3.0, 1.5])
    sim = np.array([1.1, 2.4, 4.8, 3.1, 1.6])
    sigs = calculate_signatures(sim, obs)
    assert sigs["kge"] > 0.90
    assert drip.ai.calculate_signatures(sim, obs) == sigs
    assert drip.calculate_signatures(sim, obs) == sigs

    diag = diagnose(sim, obs)
    assert "metrics" in diag and "diagnostic_notes" in diag
    assert drip.ai.diagnose(sim, obs) == diag

    assert drip.calibrate is calibrate
    assert drip.ai.calibrate is calibrate


def test_schema_version_in_state_and_config():
    assert drip.SCHEMA_VERSION == 1
    m = drip.Model.from_preset("vic")
    state = json.loads(m.state_json())
    assert state["schema_version"] == 1

    # Reject unsupported future schema_version in state_json
    state["schema_version"] = 99
    with pytest.raises(ValueError, match="schema_version"):
        m.set_state_json(json.dumps(state))

    # Reject unsupported schema_version in declarative config
    with pytest.raises(ValueError, match="schema_version"):
        drip.load_config({"schema_version": 99, "preset": "vic"})

    # Valid schema_version = 1 passes cleanly
    cfg, _ = drip.load_config({"schema_version": 1, "preset": "vic"})
    assert cfg["schema_version"] == 1


def test_diff_feature_gate_behavior():
    assert isinstance(drip.HAS_DIFF, bool)
    if not drip.HAS_DIFF:
        with pytest.raises(ImportError, match="diff"):
            drip.NeuralTrainer()

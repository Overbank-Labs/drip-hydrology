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

"""Hydrological goodness-of-fit signatures and hydrograph error diagnostics."""

from __future__ import annotations

from typing import Any
import numpy as np


def calculate_signatures(simulated: np.ndarray, observed: np.ndarray) -> dict[str, float]:
    """Compute benchmark hydrological signatures and goodness-of-fit metrics (KGE, NSE, PBIAS, RMSE)."""
    sim = np.asarray(simulated, dtype=np.float64)
    obs = np.asarray(observed, dtype=np.float64)
    mask = ~np.isnan(sim) & ~np.isnan(obs)
    s = sim[mask]
    o = obs[mask]

    if len(s) == 0:
        return {"kge": -999.0, "nse": -999.0, "pbias": 0.0, "rmse": 0.0}

    mean_o = np.mean(o)
    mean_s = np.mean(s)
    std_o = np.std(o)
    std_s = np.std(s)

    # 1. Nash-Sutcliffe Efficiency (NSE)
    denom = np.sum((o - mean_o) ** 2)
    nse = 1.0 - (np.sum((o - s) ** 2) / (denom + 1e-12))

    # 2. Pearson correlation coefficient r
    cov = np.sum((s - mean_s) * (o - mean_o))
    r = cov / ((std_s * std_o * len(s)) + 1e-12)

    # 3. Kling-Gupta Efficiency (KGE, Kling et al. 2012)
    alpha = std_s / (std_o + 1e-12)
    beta = mean_s / (mean_o + 1e-12)
    kge = 1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2)

    # 4. Percent Bias (PBIAS)
    pbias = 100.0 * np.sum(s - o) / (np.sum(o) + 1e-12)

    # 5. Root Mean Square Error (RMSE)
    rmse = np.sqrt(np.mean((s - o) ** 2))

    return {
        "kge": float(kge),
        "nse": float(nse),
        "pearson_r": float(r),
        "alpha_variability": float(alpha),
        "beta_bias": float(beta),
        "pbias_percent": float(pbias),
        "rmse": float(rmse),
    }


def diagnose(simulated: np.ndarray, observed: np.ndarray) -> dict[str, Any]:
    """Diagnose simulation performance, identify hydrological error patterns, and formulate hints."""
    sigs = calculate_signatures(simulated, observed)
    notes = []

    if sigs["kge"] > 0.75:
        notes.append("Excellent overall streamflow dynamics (KGE > 0.75).")
    elif sigs["kge"] < 0.4:
        notes.append("Poor hydrograph agreement (KGE < 0.4); model structure or parameter bounds need tuning.")

    if sigs["pbias_percent"] > 15.0:
        notes.append(f"Model overpredicts total runoff volume (+{sigs['pbias_percent']:.1f}%). Increase PET demand or canopy interception.")
    elif sigs["pbias_percent"] < -15.0:
        notes.append(f"Model underpredicts total volume ({sigs['pbias_percent']:.1f}%). Decrease PET or increase infiltration capacity.")

    if sigs["alpha_variability"] > 1.25:
        notes.append(f"Hydrograph is overly peaky/flashy (alpha={sigs['alpha_variability']:.2f}). Increase baseflow retention or routing lag.")
    elif sigs["alpha_variability"] < 0.8:
        notes.append(f"Hydrograph is excessively damped (alpha={sigs['alpha_variability']:.2f}). Consider increasing infiltration-excess runoff.")

    return {
        "metrics": sigs,
        "diagnostic_notes": notes,
    }

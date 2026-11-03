"""AI tools for automated physics selection, parameterization priors, and diagnostic hypothesis testing."""

from __future__ import annotations
import json
from typing import Any, Tuple
import numpy as np
from ._drip import ModelConfig, schema


def calculate_signatures(simulated: np.ndarray, observed: np.ndarray) -> dict[str, float]:
    """Compute benchmark hydrological signatures and goodness-of-fit metrics."""
    sim = np.asarray(simulated, dtype=np.float64)
    obs = np.asarray(observed, dtype=np.float64)
    mask = ~np.isnan(sim) & ~np.isnan(obs)
    s = sim[mask]
    o = obs[mask]

    if len(s) == 0:
        return {"kge": -999.0, "nse": -999.0, "pbias": 0.0, "rmse": 0.0}

    # Mean and std
    mean_o = np.mean(o)
    mean_s = np.mean(s)
    std_o = np.std(o)
    std_s = np.std(s)

    # 1. NSE
    denom = np.sum((o - mean_o) ** 2)
    nse = 1.0 - (np.sum((o - s) ** 2) / (denom + 1e-12))

    # 2. Pearson r
    cov = np.sum((s - mean_s) * (o - mean_o))
    r = cov / ((std_s * std_o * len(s)) + 1e-12)

    # 3. KGE (Kling-Gupta Efficiency, 2012)
    alpha = std_s / (std_o + 1e-12)
    beta = mean_s / (mean_o + 1e-12)
    kge = 1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2)

    # 4. PBIAS
    pbias = 100.0 * np.sum(s - o) / (np.sum(o) + 1e-12)

    # 5. RMSE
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


def design_model(
    basin_description: str,
    client: Any = None,
    model: str = "gpt-4o",
) -> Tuple[ModelConfig, str]:
    """Use an LLM with the drip catalog schema to choose physics formulations for a basin.
    
    If client is None, returns a rule-based expert recommendation based on hydrological keywords.
    """
    catalog = json.loads(schema())

    # Fallback to expert rule-based configuration if no LLM client is provided
    desc = basin_description.lower()

    snow = "temp_index"
    if any(k in desc for k in ["alpine", "glacier", "mountain", "energy balance", "high elevation"]):
        snow = "energy_balance_2layer"

    infil = "vic_variable_infiltration"
    if any(k in desc for k in ["arid", "monsoon", "flash", "crust", "horton", "thunderstorm"]):
        infil = "green_ampt"
    elif any(k in desc for k in ["clay", "richards"]):
        infil = "richards_1d_finite_vol"

    gw = "unconfined_water_table"
    if any(k in desc for k in ["karst", "limestone", "sinkhole", "spring", "cave"]):
        gw = "karst_dual_porosity"
    elif any(k in desc for k in ["deep bedrock", "perched", "shallow bedrock"]):
        gw = "linear_reservoir"

    stream_aq = "one_way_gaining"
    if any(k in desc for k in ["losing", "ephemeral", "dry riverbed", "alluvial"]):
        stream_aq = "riverbed_conductance"

    routing = "muskingum_cunge"
    if any(k in desc for k in ["steep channel", "torrent", "kinematic"]):
        routing = "kinematic_wave"

    cfg = ModelConfig(
        snow=snow,
        infiltration=infil,
        groundwater=gw,
        stream_aquifer=stream_aq,
        routing=routing,
    )

    if client is None:
        rationale = (
            f"Expert rule-based selection: selected snow={snow}, infiltration={infil}, "
            f"groundwater={gw}, stream_aquifer={stream_aq}, routing={routing} from description cues."
        )
        return cfg, rationale

    prompt = f"""You are an expert hydrologist. Given the following basin description:
"{basin_description}"

And the drip physics catalog:
{json.dumps(catalog['physics_stages'], indent=2)}

Select the most appropriate physics option for each stage. Return a valid JSON object with keys:
"rain_snow", "canopy", "snow", "et", "infiltration", "percolation", "baseflow", "groundwater", "lateral_gw", "stream_aquifer", "routing", and "rationale".
"""
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    result = json.loads(response.choices[0].message.content)
    rationale = result.pop("rationale", "Configured by LLM")
    dt = result.pop("dt_seconds", 86400.0)
    cfg = ModelConfig(**result, dt_seconds=dt)
    return cfg, rationale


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

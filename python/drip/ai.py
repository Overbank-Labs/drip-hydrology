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


def calibrate(
    model: Any,
    precip_mm: np.ndarray,
    temp_c: np.ndarray,
    observed_flow: np.ndarray,
    solar_rad: np.ndarray | None = None,
    parameter_bounds: dict[str, tuple[float, float]] | None = None,
    initial_values: dict[str, float] | None = None,
    max_evals: int = 250,
    metric: str = "kge",
    area_scale: float = 1.0,
    seed: int = 42,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Calibrate model parameters using Dynamically Dimensioned Search (DDS).
    
    DDS (Tolson & Shoemaker, 2007) is an efficient, robust heuristic algorithm designed 
    specifically for multi-parameter hydrological model calibration.
    """
    rng = np.random.default_rng(seed)

    if parameter_bounds is None:
        parameter_bounds = {
            "canopy_max_storage_mm": (1.0, 8.0),
            "vic_b_infilt": (0.02, 0.70),
            "linear_interflow_k": (0.005, 0.20),
            "arno_d1": (2.0, 40.0),
            "arno_d2": (0.15, 0.85),
            "baseflow_k": (0.002, 0.08),
            "karst_conduit_k": (0.02, 0.40),
            "karst_exchange_k": (0.005, 0.20),
        }

    param_names = list(parameter_bounds.keys())
    lows = np.array([parameter_bounds[k][0] for k in param_names])
    highs = np.array([parameter_bounds[k][1] for k in param_names])

    # Initial guess: from initial_values if provided, else midpoint of bounds
    if initial_values:
        current_x = np.array([
            float(initial_values.get(k, (lows[i] + highs[i]) / 2.0))
            for i, k in enumerate(param_names)
        ])
    else:
        current_x = (lows + highs) / 2.0
    best_x = current_x.copy()

    def eval_candidate(x_vec: np.ndarray) -> float:
        model.reset()
        for k, v in zip(param_names, x_vec):
            model.set_param(k, float(v))
        res = model.run(precip_mm, temp_c, solar_rad=solar_rad)
        sim_q = res["streamflow_m3_s"] * area_scale
        sigs = calculate_signatures(sim_q, observed_flow)
        val = sigs.get(metric, -999.0)
        return val

    best_score = eval_candidate(best_x)

    # DDS loop
    r = 0.2  # perturbation parameter
    for step in range(1, max_evals + 1):
        # Probability of including each coordinate in perturbation
        p = 1.0 - (np.log(step) / np.log(max_evals)) if max_evals > 1 else 1.0
        mask = rng.random(len(param_names)) < p
        if not np.any(mask):
            mask[rng.integers(0, len(param_names))] = True

        candidate_x = best_x.copy()
        sigma = r * (highs - lows)
        perturb = rng.normal(0.0, sigma)
        candidate_x[mask] += perturb[mask]

        # Reflection boundary condition
        for i in range(len(param_names)):
            if candidate_x[i] < lows[i]:
                candidate_x[i] = lows[i] + (lows[i] - candidate_x[i])
                if candidate_x[i] > highs[i]:
                    candidate_x[i] = lows[i]
            elif candidate_x[i] > highs[i]:
                candidate_x[i] = highs[i] - (candidate_x[i] - highs[i])
                if candidate_x[i] < lows[i]:
                    candidate_x[i] = highs[i]

        score = eval_candidate(candidate_x)
        if score > best_score:
            best_score = score
            best_x = candidate_x.copy()

    best_params = {k: float(v) for k, v in zip(param_names, best_x)}

    # Final run with best parameters
    model.reset()
    for k, v in best_params.items():
        model.set_param(k, v)
    final_res = model.run(precip_mm, temp_c, solar_rad=solar_rad)
    final_sim_q = final_res["streamflow_m3_s"] * area_scale
    final_eval = diagnose(final_sim_q, observed_flow)
    final_eval["simulated_flow"] = final_sim_q
    final_eval["best_score"] = best_score
    final_eval["metric"] = metric

    return best_params, final_eval


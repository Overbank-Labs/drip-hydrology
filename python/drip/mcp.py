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

"""Model Context Protocol (MCP) server for the drip hydrology model."""

from __future__ import annotations
import json
import os
from pathlib import Path
import sys
import numpy as np
from ._drip import Model, ModelConfig, schema
from .metrics import calculate_signatures
from .config import run_from_config

MAX_MCP_LINE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_MCP_GRID_CELLS = 1_000_000
MAX_MCP_EVALS = 10_000
MAX_MCP_WORKERS = min(os.cpu_count() or 4, 16)


def _mcp_security_policy() -> tuple[Path, bool, bool]:
    allowed_root = Path(os.environ.get("DRIP_MCP_ROOT", os.getcwd())).resolve()
    allow_writes = os.environ.get("DRIP_MCP_ALLOW_WRITES", "0") == "1"
    allow_network = os.environ.get("DRIP_MCP_ALLOW_NETWORK", "0") == "1"
    return allowed_root, allow_writes, allow_network


def _sanitize_workflow_cfg(cfg: dict) -> dict:
    clean = dict(cfg)
    domain = clean.get("domain")
    if isinstance(domain, dict) and "shape" in domain:
        sh = domain["shape"]
        if len(sh) == 2 and int(sh[0]) * int(sh[1]) > MAX_MCP_GRID_CELLS:
            raise ValueError(
                f"Grid shape {sh} exceeds MCP limit of {MAX_MCP_GRID_CELLS} cells"
            )
    calib = clean.get("calibration")
    if isinstance(calib, dict):
        calib_copy = dict(calib)
        if "max_evals" in calib_copy:
            calib_copy["max_evals"] = min(max(1, int(calib_copy["max_evals"])), MAX_MCP_EVALS)
        if "workers" in calib_copy:
            calib_copy["workers"] = min(max(1, int(calib_copy["workers"])), MAX_MCP_WORKERS)
        if "num_threads" in calib_copy and calib_copy["num_threads"] is not None:
            calib_copy["num_threads"] = min(max(1, int(calib_copy["num_threads"])), MAX_MCP_WORKERS)
        clean["calibration"] = calib_copy
    sim = clean.get("simulation")
    if isinstance(sim, dict):
        sim_copy = dict(sim)
        if "num_threads" in sim_copy and sim_copy["num_threads"] is not None:
            sim_copy["num_threads"] = min(max(1, int(sim_copy["num_threads"])), MAX_MCP_WORKERS)
        clean["simulation"] = sim_copy
    return clean


def handle_request(req: dict) -> dict:
    method = req.get("method")
    req_id = req.get("id")

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "drip-hydrology-mcp", "version": drip.__version__},
                "capabilities": {"tools": {}},
            },
        }

    elif method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": [
                    {
                        "name": "drip_get_catalog",
                        "description": "Get complete catalog of all selectable hydrology physics modules, model presets, and parameters.",
                        "inputSchema": {"type": "object", "properties": {}},
                    },
                    {
                        "name": "drip_simulate_basin",
                        "description": "Run a hydrological simulation for a series of weather forcings.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "precip_mm": {"type": "array", "items": {"type": "number"}},
                                "temp_c": {"type": "array", "items": {"type": "number"}},
                                "solar_rad": {"type": "array", "items": {"type": "number"}},
                                "preset": {"type": "string", "description": "Canonical preset e.g. vic, hec_hms, wflow_sbm, hbv"},
                                "params": {"type": "object", "description": "Parameter overrides dictionary"},
                                "config": {"type": "object", "description": "Explicit physics stage configuration"},
                            },
                            "required": ["precip_mm", "temp_c"],
                        },
                    },
                    {
                        "name": "drip_run_workflow",
                        "description": "Execute an end-to-end drip workflow (simulation, calibration, or multi-subbasin/grid modeling) from a declarative config dictionary or file path.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "config": {"type": "object", "description": "Declarative config dictionary"},
                                "config_path": {"type": "string", "description": "Path to TOML or JSON config file"},
                            },
                        },
                    },
                    {
                        "name": "drip_evaluate_hydrograph",
                        "description": "Compute KGE, NSE, and hydrological diagnostic signatures comparing simulated and observed streamflows.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "simulated": {"type": "array", "items": {"type": "number"}},
                                "observed": {"type": "array", "items": {"type": "number"}},
                            },
                            "required": ["simulated", "observed"],
                        },
                    },
                ]
            },
        }

    elif method == "tools/call":
        params = req.get("params", {})
        tool_name = params.get("name")
        args = params.get("arguments", {})

        try:
            if tool_name == "drip_get_catalog":
                cat = schema()
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": cat}]},
                }

            elif tool_name == "drip_simulate_basin":
                p = np.array(args.get("precip_mm", []), dtype=np.float64)
                t = np.array(args.get("temp_c", []), dtype=np.float64)
                solar = np.array(args["solar_rad"], dtype=np.float64) if "solar_rad" in args else None

                preset = args.get("preset")
                cfg_dict = args.get("config", {})
                param_dict = args.get("params", {})

                if preset:
                    model = Model.from_preset(preset)
                elif cfg_dict:
                    cfg = ModelConfig(**cfg_dict)
                    model = Model(cfg)
                else:
                    model = Model()

                for k, v in param_dict.items():
                    model.set_param(k, float(v))

                res = model.run(p, t, solar_rad=solar)
                res_json = {
                    "streamflow_m3_s": res["streamflow_m3_s"].tolist(),
                    "mean_swe_mm": res["mean_swe_mm"].tolist(),
                    "mean_soil_moisture": res["mean_soil_moisture"].tolist(),
                    "balance_error_m3": res["cumulative_balance_error_m3"],
                }
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": json.dumps(res_json, indent=2)}]},
                }

            elif tool_name == "drip_run_workflow":
                cfg_input = args.get("config") or args.get("config_path")
                if not cfg_input:
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32602, "message": "Either 'config' or 'config_path' is required"},
                    }
                allowed_root, allow_writes, allow_network = _mcp_security_policy()
                if isinstance(cfg_input, dict):
                    cfg_input = _sanitize_workflow_cfg(cfg_input)
                out = run_from_config(
                    cfg_input,
                    allowed_root=allowed_root,
                    allow_network=allow_network,
                    allow_file_writes=allow_writes,
                )
                res = out["results"]
                summary = {
                    "timesteps": len(res["streamflow_m3_s"]),
                    "mean_streamflow_m3_s": float(np.mean(res["streamflow_m3_s"])),
                    "peak_streamflow_m3_s": float(np.max(res["streamflow_m3_s"])),
                    "cumulative_balance_error_m3": float(res["cumulative_balance_error_m3"]),
                    "calibrated_params": out.get("calibrated_params"),
                    "diagnostics": out.get("diagnostics"),
                }
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": json.dumps(summary, indent=2)}]},
                }

            elif tool_name == "drip_evaluate_hydrograph":
                sim = np.array(args.get("simulated", []), dtype=np.float64)
                obs = np.array(args.get("observed", []), dtype=np.float64)
                metrics = calculate_signatures(sim, obs)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": json.dumps(metrics, indent=2)}]},
                }

            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {tool_name}"},
            }
        except Exception as e:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": str(e)},
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method {method} not handled"},
    }


def main():
    """Stdio JSON-RPC loop with bounded line size."""
    while True:
        line = sys.stdin.readline(MAX_MCP_LINE_BYTES + 1)
        if not line:
            break
        if len(line) > MAX_MCP_LINE_BYTES:
            sys.stdout.write(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32600, "message": "Request exceeds maximum allowed size"},
                    }
                )
                + "\n"
            )
            sys.stdout.flush()
            # Drain remainder of oversized line
            while not line.endswith("\n"):
                chunk = sys.stdin.readline(MAX_MCP_LINE_BYTES)
                if not chunk:
                    break
                line = chunk
            continue
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            resp = handle_request(req)
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
        except Exception as e:
            sys.stderr.write(f"Error handling MCP request: {e}\n")


if __name__ == "__main__":
    main()

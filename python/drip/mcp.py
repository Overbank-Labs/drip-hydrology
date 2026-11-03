"""Model Context Protocol (MCP) server for the drip hydrology model."""

from __future__ import annotations
import json
import sys
import numpy as np
from ._drip import Model, ModelConfig, schema
from .ai import calculate_signatures


def handle_request(req: dict) -> dict:
    method = req.get("method")
    req_id = req.get("id")

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "drip-hydrology-mcp", "version": "0.1.0"},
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
                        "description": "Get complete catalog of all selectable hydrology physics modules and parameters.",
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
                                "config": {"type": "object"},
                            },
                            "required": ["precip_mm", "temp_c"],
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
            cfg_dict = args.get("config", {})
            cfg = ModelConfig(**cfg_dict) if cfg_dict else ModelConfig()
            model = Model(cfg)
            res = model.run(p, t)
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

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method {method} not handled"},
    }


def main():
    """Stdio JSON-RPC loop."""
    for line in sys.stdin:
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

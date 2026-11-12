# CLI Reference

`drip` provides command-line interfaces for running simulations from declarative configuration files, generating schema definitions, and connecting AI coding assistants via MCP.

---

## 1. `drip-run` (Python Declarative Runner)

Executes an end-to-end simulation or calibration workflow defined in a TOML or JSON file.

### Usage
```bash
drip-run <config.toml | config.json>
```

### Examples
```bash
# Run simulation for the Paint Rock River basin
drip-run examples/paint_rock.toml
```

### Output Summary Printed to Terminal:
```text
🌊 drip: Executing simulation from examples/paint_rock.toml...

Simulation Complete:
  • Timesteps Simulated: 181
  • Mean Streamflow:     24.12 m³/s
  • Peak Streamflow:     148.90 m³/s
  • Cumulative Balance:  1.421085e-14 m³

Diagnostic Evaluation against Observations:
  • KGE:                 0.825
  • NSE:                 0.812
  • Pearson r:           0.915
  • PBIAS:               -3.4%
```

---

## 2. `drip-mcp` (Model Context Protocol Server)

Communicates over standard I/O (`stdio`) using JSON-RPC 2.0 to expose hydrological modeling tools to AI agents and coding harness environments (Claude Desktop, OpenCode, Cursor).

### Usage
```bash
drip-mcp
```

### Registered Tools:
1. **`drip_get_catalog`**: Returns complete JSON metadata for all 12 physics stages, presets, and parameter bounds.
2. **`drip_simulate_basin`**: Runs a simulation given precipitation, temperature, optional solar radiation, preset, and configuration dict.
3. **`drip_run_workflow`**: Executes an end-to-end simulation or calibration workflow from a declarative configuration dict or path.
4. **`drip_evaluate_hydrograph`**: Evaluates KGE, NSE, Pearson $r$, $\alpha$ variability, and volume bias.

---

## 3. Command-Line Schema & Workflow Inspection (`drip`)

The `drip` executable (aliased to `drip-run`) provides instant command-line access to the model catalog and declarative workflow execution:

```bash
# Print complete model catalog and parameter metadata as JSON
drip --schema > catalog.json

# Run basin simulation, calibration, or distributed modeling from configuration
drip examples/paint_rock.toml
```

| Flag | Short | Description |
|:---|:---:|:---|
| `--schema` | `-s` | Output complete model catalog, preset definitions, and parameter bounds as JSON |
| `--help` | `-h` | Display command-line usage information |

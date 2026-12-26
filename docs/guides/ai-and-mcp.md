# AI Assistance & Model Context Protocol (MCP)

`drip` includes utilities for programmatic model selection, hydrograph signature diagnostics, and a Model Context Protocol (MCP) server for automated agent interaction.

---

## 1. Automated Model Design (`design_model`)

Setting up an appropriate model structure for an unfamiliar catchment typically requires manually mapping landscape characteristics (e.g., karst terrain, shallow soils, losing channels) to individual process options. The `drip.ai.design_model` function automates this mapping.

### Rule-Based Expert System (No External API Keys)
Uses keyword matching over catchment descriptions to select physical modules:

```python
from drip.ai import design_model

config, rationale = design_model(
    "High elevation semi-arid basin in northern New Mexico with rocky soils, "
    "winter snowpack, spring snowmelt peaks, and monsoon flash floods with losing reaches."
)

print(rationale)
# -> Expert rule-based selection: selected snow=energy_balance_2layer, infiltration=green_ampt,
#    groundwater=unconfined_water_table, stream_aquifer=riverbed_conductance, routing=muskingum_cunge
```

### LLM-Backed Model Selection
Passing an OpenAI API client allows an LLM to evaluate the catchment description directly against `drip`'s complete JSON parameter and physics schema:

```python
from openai import OpenAI
from drip.ai import design_model

client = OpenAI()
config, rationale = design_model(
    "Karst spring-fed limestone watershed in middle Tennessee with rapid conduit drainage.",
    client=client,
    model="gpt-4o",
)

print("Selected Config:", config)
print("Rationale:", rationale)
```

---

## 2. Hydrograph Diagnostics (`diagnose`)

The `drip.ai.diagnose` function compares simulated and observed hydrographs, computes standard statistical signatures (KGE, NSE, Pearson $r$, $\alpha$ variability, $\beta$ bias, and PBIAS), and generates targeted parameter tuning suggestions:

```python
from drip.ai import diagnose

eval_results = diagnose(simulated=sim_q, observed=obs_q)

print(f"KGE: {eval_results['metrics']['kge']:.3f}")
for note in eval_results["diagnostic_notes"]:
    print("-", note)
```

Common diagnostic patterns flagged:
- **Excessive runoff volume ($\text{PBIAS} > +15\%$)**: Suggests increasing PET demand, raising canopy interception capacity, or adjusting infiltration thresholds.
- **Underpredicted volume ($\text{PBIAS} < -15\%$)**: Suggests lowering PET, reducing soil storage capacity, or increasing baseflow recession rates.
- **Overly flashy hydrograph ($\alpha > 1.25$)**: Suggests increasing routing attenuation ($K, X$ or Manning's $n$) or increasing subsurface retention.
- **Damped peak discharge ($\alpha < 0.80$)**: Suggests increasing infiltration-excess surface runoff or decreasing routing lag.

---

## 3. Model Context Protocol (`drip-mcp`)

`drip-mcp` is an operational JSON-RPC 2.0 server running over standard I/O (`stdio`). It allows AI tools (such as Claude Desktop, OpenCode, and Cursor) to execute hydrological modeling tasks directly.

### Registered Tools

| Tool Name | Arguments | Output | Purpose |
|:---|:---|:---|:---|
| `drip_get_catalog` | None | JSON string | Returns complete physics schema, valid options, and parameter bounds. |
| `drip_simulate_basin` | `precip_mm`, `temp_c`, `config` | JSON object | Runs a simulation and returns streamflow, SWE, soil moisture, and mass error. |
| `drip_evaluate_hydrograph` | `simulated`, `observed` | JSON object | Computes hydrological signatures (KGE, NSE, $r$, $\alpha$, $\beta$, PBIAS). |

### Configuring Clients

Add the server entry to your client configuration file (e.g., `claude_desktop_config.json` or `opencode.json`):

```json
{
  "mcpServers": {
    "drip": {
      "command": "/path/to/drip-hydrology/.venv/bin/drip-mcp"
    }
  }
}
```

Once registered, an agent can query the physical schema, configure a catchment model, run forward simulations, and evaluate hydrograph signatures iteratively.

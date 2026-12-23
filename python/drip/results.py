"""Dict-compatible simulation result container with ergonomic attribute access."""

from __future__ import annotations

from typing import Any
import numpy as np


class SimulationResult(dict):
    """Dictionary-compatible container returned by ``Model.run``, ``Model.step``, and ``Model.run_batch``.

    Supports both mapping access (``res["streamflow_m3_s"]``) and attribute access
    (``res.streamflow_m3_s``) for ergonomic interactive and production workflows.
    """

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(f"'SimulationResult' object has no attribute '{name}'") from exc

    def __dir__(self) -> list[str]:
        return sorted(set(super().__dir__()) | {k for k in self.keys() if isinstance(k, str)})

    def to_dict(self) -> dict[str, Any]:
        """Return a plain Python dictionary copy of the result fields."""
        return dict(self)

    def __repr__(self) -> str:
        parts = []
        for k, v in self.items():
            if isinstance(v, np.ndarray):
                parts.append(f"{k}=ndarray{tuple(v.shape)}")
            elif isinstance(v, float):
                parts.append(f"{k}={v:.4g}")
            else:
                parts.append(f"{k}={v!r}")
        return f"SimulationResult({', '.join(parts)})"

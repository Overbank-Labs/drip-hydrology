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

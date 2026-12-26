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

"""Data ingestion and web service connectors for drip-hydrology.

Re-exports validated USGS NWIS, Open-Meteo, and EPA NHDPlus connectors alongside
declarative TOML/JSON pipeline loaders.
"""

from __future__ import annotations

from .config import (
    build_from_config,
    fetch_nhdplus_hydrography,
    fetch_openmeteo_weather,
    fetch_usgs_flow,
    load_config,
    load_forcings,
    load_observations,
    run_from_config,
)
from .timestamps import (
    normalize_reach_series,
    normalize_step_reach_vec,
    parse_single_timestamp,
    parse_timestamps,
)

__all__ = [
    "fetch_usgs_flow",
    "fetch_openmeteo_weather",
    "fetch_nhdplus_hydrography",
    "load_config",
    "load_forcings",
    "load_observations",
    "build_from_config",
    "run_from_config",
    "parse_timestamps",
    "parse_single_timestamp",
    "normalize_reach_series",
    "normalize_step_reach_vec",
]

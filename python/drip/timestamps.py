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

"""Timestamp parsing and sparse reach water-management array normalization."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
import numpy as np


def _epoch_seconds_to_calendar(epoch_s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert 1D float64 Unix epoch seconds to (months[1..12], day_of_year[1..366], hour_of_day[0..24))."""
    n = len(epoch_s)
    months = np.empty(n, dtype=np.uint8)
    doy = np.empty(n, dtype=np.float64)
    hod = np.empty(n, dtype=np.float64)
    for i, sec in enumerate(epoch_s):
        dt = datetime.fromtimestamp(float(sec), tz=timezone.utc)
        tt = dt.timetuple()
        months[i] = tt.tm_mon
        frac_hour = dt.hour + dt.minute / 60.0 + dt.second / 3600.0
        hod[i] = frac_hour
        doy[i] = float(tt.tm_yday) + frac_hour / 24.0
    return months, doy, hod


def parse_timestamps(timestamps: Any, expected_len: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse timestamps (datetime64, DatetimeIndex, ISO strings, datetimes, or Unix seconds)
    into `(months: uint8[T], day_of_year: float64[T], hour_of_day: float64[T])`.
    """
    arr = np.asarray(timestamps)
    if arr.ndim != 1:
        raise ValueError(f"timestamps must be 1D, got shape {arr.shape}")
    if expected_len is not None and len(arr) != expected_len:
        raise ValueError(
            f"timestamps length ({len(arr)}) does not match forcing timestep count ({expected_len})"
        )

    if np.issubdtype(arr.dtype, np.datetime64):
        # Convert any datetime64 precision directly to UTC epoch seconds in C/NumPy
        epoch_s = arr.astype("datetime64[s]").astype(np.int64).astype(np.float64)
        return _epoch_seconds_to_calendar(epoch_s)

    if np.issubdtype(arr.dtype, np.number):
        return _epoch_seconds_to_calendar(arr.astype(np.float64))

    # Strings or Python datetime objects
    n = len(arr)
    months = np.empty(n, dtype=np.uint8)
    doy = np.empty(n, dtype=np.float64)
    hod = np.empty(n, dtype=np.float64)
    for i, item in enumerate(timestamps):
        if isinstance(item, datetime):
            dt = item
        elif hasattr(item, "to_pydatetime"):
            dt = item.to_pydatetime()
        else:
            s = str(item).strip()
            if s.endswith("Z"):
                s = s[:-1] + "+00:00"
            dt = datetime.fromisoformat(s)
        tt = dt.timetuple()
        months[i] = tt.tm_mon
        frac_hour = dt.hour + dt.minute / 60.0 + dt.second / 3600.0
        hod[i] = frac_hour
        doy[i] = float(tt.tm_yday) + frac_hour / 24.0
    return months, doy, hod


def parse_single_timestamp(timestamp: Any) -> tuple[int, float, float]:
    """Parse a single timestamp scalar into `(month: int, day_of_year: float, hour_of_day: float)`."""
    m, d, h = parse_timestamps([timestamp], expected_len=1)
    return int(m[0]), float(d[0]), float(h[0])


def normalize_reach_series(
    data: Any,
    n_steps: int,
    n_reaches: int,
    name: str,
    fill_value: float = 0.0,
) -> np.ndarray:
    """Normalize reach water-management time series into contiguous float64[n_steps, n_reaches].

    Accepts:
      - 2D array `[T, N_reach]`
      - 1D array `[T]` (when `n_reaches == 1`)
      - Sparse dict `{reach_idx: 1D array [T] or scalar float}`
    """
    if isinstance(data, dict):
        out = np.full((n_steps, n_reaches), fill_value, dtype=np.float64)
        for r_key, series in data.items():
            r_idx = int(r_key)
            if r_idx < 0 or r_idx >= n_reaches:
                raise IndexError(f"{name} reach index {r_idx} out of bounds ({n_reaches} reaches)")
            arr = np.asarray(series, dtype=np.float64)
            if arr.ndim == 0:
                out[:, r_idx] = float(arr)
            elif arr.ndim == 1 and len(arr) == n_steps:
                out[:, r_idx] = arr
            else:
                raise ValueError(
                    f"{name}[{r_idx}] must be scalar or length {n_steps}, got shape {arr.shape}"
                )
        return out

    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim == 1:
        if len(arr) != n_steps:
            raise ValueError(f"{name} length {len(arr)} does not match n_steps {n_steps}")
        if n_reaches != 1:
            raise ValueError(
                f"1D {name} is only valid for single-reach models; pass 2D [T, {n_reaches}] or {{reach_idx: array}}"
            )
        return np.ascontiguousarray(arr.reshape(n_steps, 1), dtype=np.float64)
    if arr.ndim == 2:
        if arr.shape != (n_steps, n_reaches):
            raise ValueError(
                f"{name} shape {arr.shape} does not match expected ({n_steps}, {n_reaches})"
            )
        return np.ascontiguousarray(arr, dtype=np.float64)
    raise ValueError(f"{name} must be 1D, 2D, or dict[reach_idx, series], got shape {arr.shape}")


def normalize_step_reach_vec(
    data: Any,
    n_reaches: int,
    name: str,
    fill_value: float = 0.0,
) -> np.ndarray:
    """Normalize single-step reach control input into float64[n_reaches]."""
    if isinstance(data, dict):
        out = np.full(n_reaches, fill_value, dtype=np.float64)
        for r_key, val in data.items():
            r_idx = int(r_key)
            if r_idx < 0 or r_idx >= n_reaches:
                raise IndexError(f"{name} reach index {r_idx} out of bounds ({n_reaches} reaches)")
            out[r_idx] = float(val)
        return out
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(n_reaches, float(arr), dtype=np.float64)
    if arr.ndim == 1 and len(arr) == n_reaches:
        return np.ascontiguousarray(arr, dtype=np.float64)
    raise ValueError(f"{name} must be scalar, length {n_reaches}, or dict, got shape {arr.shape}")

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

"""Reproducible throughput and multi-core scaling benchmark for drip-hydrology."""

from __future__ import annotations

import time
import numpy as np
import drip


def run_benchmarks() -> dict[str, float]:
    avail = drip.available_threads()
    print(f"drip throughput benchmark | detected threads: {avail} | HAS_DIFF={drip.HAS_DIFF}")
    print("-" * 78)

    results: dict[str, float] = {}

    # 1. Single-model gridded simulation (10,000 cells x 365 days = 3.65M cell-days)
    ny, nx, T = 100, 100, 365
    m = drip.create_grid_model(shape=(ny, nx), dx_m=1000.0, dy_m=1000.0, preset="vic")
    p = np.full((T, ny, nx), 5.0, dtype=np.float64)
    t = np.full((T, ny, nx), 12.0, dtype=np.float64)

    # Warmup
    m.run(p[:5], t[:5], return_grids=False, num_threads=1)
    m.run(p[:5], t[:5], return_grids=False, num_threads=avail)

    timings: dict[int, float] = {}
    for nt in sorted({1, 4, avail}):
        m.reset()
        t0 = time.perf_counter()
        m.run(p, t, return_grids=False, num_threads=nt)
        dt = time.perf_counter() - t0
        timings[nt] = dt
        mcells_s = (ny * nx * T / dt) / 1e6
        print(
            f"10k cells x 365d (return_grids=False) | threads={nt:2d}: "
            f"{dt*1000:7.1f} ms | {mcells_s:5.2f}M cell-d/s ({timings[1]/dt:.2f}x)"
        )
    results["grid_10k_365d_1t_ms"] = timings[1] * 1000.0
    results["grid_10k_365d_max_ms"] = timings[avail] * 1000.0

    # 2. D8 Kinematic Wave cascade (10,000 cells x 180 days)
    flow_dir = np.full((ny, nx), 4, dtype=np.int32)
    flow_dir[9::10, :] = 0
    cfg_kw = drip.ModelConfig.from_preset("vic")
    cfg_kw = drip.ModelConfig(
        **{**{k: v for k, v in cfg_kw.to_dict().items() if k != "dt_seconds"}, "transform": "kinematic_wave"},
        dt_seconds=86400.0,
    )
    m_ov = drip.create_grid_model(
        shape=(ny, nx), dx_m=500.0, dy_m=500.0, config=cfg_kw, preset="vic", flow_dir=flow_dir
    )
    ov_t = {}
    for nt in sorted({1, avail}):
        m_ov.reset()
        t0 = time.perf_counter()
        m_ov.run(p[:180], t[:180], return_grids=False, num_threads=nt)
        ov_t[nt] = time.perf_counter() - t0
        mcells_s = (ny * nx * 180 / ov_t[nt]) / 1e6
        print(
            f"10k D8 KW cascade x 180d              | threads={nt:2d}: "
            f"{ov_t[nt]*1000:7.1f} ms | {mcells_s:5.2f}M cell-d/s ({ov_t[1]/ov_t[nt]:.2f}x)"
        )
    results["d8_10k_180d_max_ms"] = ov_t[avail] * 1000.0

    # 3. Native Rust run_batch (32 members x 2,500 cells x 180 days = 14.4M cell-days)
    m2 = drip.create_grid_model(shape=(50, 50), dx_m=1000.0, dy_m=1000.0, preset="vic")
    p2 = np.full((180, 50, 50), 6.0, dtype=np.float64)
    t2 = np.full((180, 50, 50), 11.0, dtype=np.float64)
    psets = [{"vic_b_infilt": 0.05 + 0.015 * i, "arno_d1": 5.0 + i * 0.5} for i in range(32)]

    t0 = time.perf_counter()
    m2.run_batch(psets, p2, t2, num_threads=avail)
    dt_batch = time.perf_counter() - t0
    mcells_batch = (32 * 2500 * 180 / dt_batch) / 1e6
    print(
        f"run_batch 32 x 2.5k cells x 180d      | threads={avail:2d}: "
        f"{dt_batch*1000:7.1f} ms | {mcells_batch:5.2f}M cell-d/s"
    )
    results["run_batch_32x2500_max_ms"] = dt_batch * 1000.0
    return results


if __name__ == "__main__":
    run_benchmarks()

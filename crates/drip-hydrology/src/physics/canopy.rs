// Copyright 2026 Overbank Labs LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use crate::config::CanopyOption;
use crate::types::HruParams;

/// Step canopy interception and throughfall drainage.
/// Dynamically scales canopy storage capacity with monthly LAI phenology.
/// Returns (new_canopy_storage_mm, throughfall_mm).
/// Conserves mass strictly: initial_storage + rain_mm == new_storage + throughfall.
pub fn step_canopy(
    current_storage_mm: f64,
    rain_mm: f64,
    params: &HruParams,
    option: CanopyOption,
    dt_seconds: f64,
    month_idx: usize,
) -> (f64, f64) {
    if rain_mm <= 0.0 && current_storage_mm <= 0.0 {
        return (0.0, 0.0);
    }

    let capacity = if params.monthly_lai.len() == 12 {
        let cur_lai = params.monthly_lai[month_idx.min(11)].max(0.01);
        let mean_lai: f64 = params.monthly_lai.iter().sum::<f64>() / 12.0;
        let scale = if mean_lai > 0.0 { cur_lai / mean_lai } else { 1.0 };
        (params.canopy_max_storage_mm * scale).max(0.0)
    } else {
        params.canopy_max_storage_mm.max(0.0)
    };

    match option {
        CanopyOption::Bucket => {
            let total = current_storage_mm + rain_mm;
            if total > capacity {
                (capacity, total - capacity)
            } else {
                (total, 0.0)
            }
        }
        CanopyOption::Rutter => {
            // Rutter model: free throughfall fraction from canopy_gap_fraction (default 0.15)
            let free_throughfall_fraction = params.canopy_gap_fraction.clamp(0.0, 1.0);
            let direct_throughfall = rain_mm * free_throughfall_fraction;
            let intercepted = rain_mm * (1.0 - free_throughfall_fraction);
            let mut storage = current_storage_mm + intercepted;

            let drainage = if storage > capacity {
                // Exponential drainage when storage exceeds capacity (canopy_drainage_coeff in 1/h)
                let excess = storage - capacity;
                let k = params.canopy_drainage_coeff.max(1e-5);
                let drain = excess * (1.0 - (-k * dt_seconds / 3600.0).exp());
                drain.min(excess)
            } else {
                0.0
            };

            storage -= drainage;
            let total_throughfall = direct_throughfall + drainage;
            (storage, total_throughfall)
        }
        CanopyOption::Gash => {
            crate::physics::wflow::step_gash_canopy(
                current_storage_mm,
                rain_mm,
                params,
                month_idx,
            )
        }
        CanopyOption::ModifiedRutter => {
            crate::physics::wflow::step_modified_rutter_canopy(
                current_storage_mm,
                rain_mm,
                params,
                month_idx,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_canopy_mass_conservation() {
        let params = HruParams::default();
        let rain = 15.0;
        let initial_storage = 1.0;

        for opt in [
            CanopyOption::Bucket,
            CanopyOption::Rutter,
            CanopyOption::Gash,
            CanopyOption::ModifiedRutter,
        ] {
            let (new_storage, throughfall) =
                step_canopy(initial_storage, rain, &params, opt, 3600.0, 6);
            let diff = (initial_storage + rain) - (new_storage + throughfall);
            assert!(diff.abs() < 1e-12, "Canopy mass imbalance for {opt:?}: {diff}");
        }
    }
}

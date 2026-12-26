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

use crate::config::RainSnowOption;
use crate::types::{Forcing, HruParams};

/// Partition total precipitation into rain and snow (in mm).
/// Guarantees rain + snow == precip.
pub fn partition_rain_snow(
    forcing: &Forcing,
    params: &HruParams,
    option: RainSnowOption,
) -> (f64, f64) {
    let p = forcing.precip_mm.max(0.0);
    if p <= 0.0 {
        return (0.0, 0.0);
    }

    match option {
        RainSnowOption::Threshold => {
            if forcing.temp_c <= params.snow_t_thresh_c {
                (0.0, p)
            } else {
                (p, 0.0)
            }
        }
        RainSnowOption::LinearRamp => {
            let t_min = params.snow_t_thresh_c - 1.0;
            let t_max = params.snow_t_thresh_c + 1.0;
            if forcing.temp_c <= t_min {
                (0.0, p)
            } else if forcing.temp_c >= t_max {
                (p, 0.0)
            } else {
                let rain_frac = (forcing.temp_c - t_min) / (t_max - t_min);
                let rain = p * rain_frac;
                (rain, p - rain)
            }
        }
        RainSnowOption::WetBulb => {
            // Psychrometric approximation of wet-bulb temperature from T and relative humidity.
            // Saturated vapor pressure (kPa) via Tetens equation
            let es = 0.61078 * (17.27 * forcing.temp_c / (forcing.temp_c + 237.3)).exp();
            let rh = (forcing.vapor_pressure_kpa / es.max(0.01) * 100.0).clamp(5.0, 100.0);
            let t = forcing.temp_c;
            // Stull (2011) empirical formula for wet bulb temperature
            let tw = t * (0.151977 * (rh + 8.313659).sqrt()).atan()
                + (t + rh).atan()
                - (rh - 1.676331).atan()
                + 0.00391838 * rh.powf(1.5) * (0.023101 * rh).atan()
                - 4.686035;

            if tw <= params.snow_t_thresh_c {
                (0.0, p)
            } else {
                (p, 0.0)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rain_snow_partition_conservation() {
        let mut forcing = Forcing::default();
        forcing.precip_mm = 25.4;
        let params = HruParams::default();

        for opt in [
            RainSnowOption::Threshold,
            RainSnowOption::LinearRamp,
            RainSnowOption::WetBulb,
        ] {
            let (r, s) = partition_rain_snow(&forcing, &params, opt);
            assert!((r + s - forcing.precip_mm).abs() < 1e-12);
        }
    }
}

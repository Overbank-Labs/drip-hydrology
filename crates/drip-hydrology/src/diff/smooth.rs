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

use candle_core::{Result, Tensor};

/// Numerically stable, smooth differentiable positive part (replaces x.max(0.0)).
/// softplus(x, beta) = relu(x) + (1 / beta) * ln(1 + exp(-beta * |x|)).
/// Stable for all x in (-inf, +inf) with no overflow or truncation.
pub fn softplus(x: &Tensor, beta: f64) -> Result<Tensor> {
    let scaled = (x * beta)?;
    let abs_scaled = scaled.abs()?;
    let neg_abs = (abs_scaled * -1.0)?;
    let exp_term = neg_abs.exp()?;
    let log1p = (exp_term + 1.0)?.log()?;
    let relu = x.relu()?;
    let smooth_part = (log1p / beta)?;
    relu + smooth_part
}

/// Smooth differentiable upper cap (replaces x.min(cap)).
/// softmin(x, cap, beta) = cap - softplus(cap - x, beta).
pub fn softmin(x: &Tensor, cap: &Tensor, beta: f64) -> Result<Tensor> {
    let diff = (cap - x)?;
    let sp = softplus(&diff, beta)?;
    cap - sp
}

/// Smooth differentiable transition gate between 0 and 1 around threshold.
/// gate(x, thresh, tau) = sigmoid((x - thresh) / tau).
pub fn smooth_gate(x: &Tensor, threshold: f64, tau: f64) -> Result<Tensor> {
    let shifted = (x - threshold)?;
    let scaled = (shifted / tau)?;
    let clamped = scaled.clamp(-30.0, 30.0)?;
    candle_nn::ops::sigmoid(&clamped)
}

/// Smooth differentiable bucket storage update with overflow.
/// Strictly conserves mass: current_storage + inflow == new_storage + overflow.
pub fn smooth_bucket_step(
    current_storage: &Tensor,
    inflow: &Tensor,
    capacity: &Tensor,
    beta: f64,
) -> Result<(Tensor, Tensor)> {
    let total = (current_storage + inflow)?;
    let new_storage = softmin(&total, capacity, beta)?;
    let overflow = (&total - &new_storage)?;
    Ok((new_storage, overflow))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn test_softplus_and_smooth_bucket_mass_conservation() -> Result<()> {
        let dev = Device::Cpu;
        let s0 = Tensor::new(&[1.0f32, 3.0f32], &dev)?;
        let inflow = Tensor::new(&[5.0f32, 2.0f32], &dev)?;
        let cap = Tensor::new(&[4.0f32, 4.0f32], &dev)?;

        let (s_new, overflow) = smooth_bucket_step(&s0, &inflow, &cap, 1.0)?;

        let total_in = (&s0 + &inflow)?;
        let total_out = (&s_new + &overflow)?;
        let diff = (total_in - total_out)?.abs()?.max(0)?.to_scalar::<f32>()?;

        assert!(diff < 1e-5, "Smooth bucket violated conservation: diff={diff}");
        Ok(())
    }
}

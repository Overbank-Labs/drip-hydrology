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

use candle_core::{Device, Result, Tensor};
use candle_nn::{linear, ops, Linear, Module, VarBuilder, VarMap};

/// Pure Rust Neural Network for estimating physically bounded hydrological parameters from sub-basin attributes.
pub struct ParameterNet {
    fc1: Linear,
    fc2: Linear,
    fc_out: Linear,
    pub bounds_min: Tensor,
    pub bounds_max: Tensor,
}

impl ParameterNet {
    /// Create a new ParameterNet with given input feature dimension and parameter physical bounds.
    pub fn new(
        in_features: usize,
        out_features: usize,
        bounds_min_vec: &[f32],
        bounds_max_vec: &[f32],
        varmap: &VarMap,
        device: &Device,
    ) -> Result<Self> {
        let vb = VarBuilder::from_varmap(varmap, candle_core::DType::F32, device);
        let hidden = 32;

        let fc1 = linear(in_features, hidden, vb.pp("fc1"))?;
        let fc2 = linear(hidden, hidden, vb.pp("fc2"))?;
        let fc_out = linear(hidden, out_features, vb.pp("fc_out"))?;

        let bounds_min = Tensor::new(bounds_min_vec, device)?.unsqueeze(0)?;
        let bounds_max = Tensor::new(bounds_max_vec, device)?.unsqueeze(0)?;

        Ok(Self {
            fc1,
            fc2,
            fc_out,
            bounds_min,
            bounds_max,
        })
    }

    /// Forward pass: maps static sub-basin attributes [N_hru, F] -> bounded parameters [N_hru, P].
    pub fn forward(&self, attributes: &Tensor) -> Result<Tensor> {
        let h1 = self.fc1.forward(attributes)?;
        let h1_act = ops::sigmoid(&h1)?; // smooth activation
        let h2 = self.fc2.forward(&h1_act)?;
        let h2_act = ops::sigmoid(&h2)?;
        let raw = self.fc_out.forward(&h2_act)?;

        // Map through sigmoid to [0, 1]
        let norm = ops::sigmoid(&raw)?;

        // Scale to [bounds_min, bounds_max]
        let range = (&self.bounds_max - &self.bounds_min)?;
        let scaled = norm.broadcast_mul(&range)?;
        scaled.broadcast_add(&self.bounds_min)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn test_parameter_net_bounds_guarantee() -> Result<()> {
        let dev = Device::Cpu;
        let varmap = VarMap::new();

        let mins = [2.0f32, 0.05f32, 0.1f32];
        let maxs = [15.0f32, 0.70f32, 0.9f32];

        let net = ParameterNet::new(4, 3, &mins, &maxs, &varmap, &dev)?;

        // Random test attributes [5 subbasins, 4 features]
        let attrs = Tensor::randn(0.0f32, 1.0f32, (5, 4), &dev)?;
        let params = net.forward(&attrs)?;

        assert_eq!(params.shape().dims(), &[5, 3]);

        let p_vec = params.to_vec2::<f32>()?;
        for row in p_vec {
            for j in 0..3 {
                assert!(
                    row[j] >= mins[j] && row[j] <= maxs[j],
                    "Parameter out of physical bounds: {} not in [{}, {}]",
                    row[j],
                    mins[j],
                    maxs[j]
                );
            }
        }

        Ok(())
    }
}

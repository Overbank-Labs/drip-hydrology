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
use candle_nn::{AdamW, Optimizer, ParamsAdamW, VarMap};

use super::engine::{DiffDripModel, DIFF_PARAM_NAMES};
use super::nn::ParameterNet;

/// Compute differentiable Kling-Gupta Efficiency (KGE) loss = 1 - KGE, masking non-finite observations.
/// Loss = sqrt((r - 1)^2 + (alpha - 1)^2 + (beta - 1)^2).
pub fn differentiable_kge_loss(sim: &Tensor, obs: &Tensor) -> Result<Tensor> {
    let obs_vals = obs.to_vec1::<f32>()?;
    let mut mask_vals = Vec::with_capacity(obs_vals.len());
    let mut clean_obs = Vec::with_capacity(obs_vals.len());
    let mut valid_count = 0usize;
    for &v in &obs_vals {
        if v.is_finite() {
            mask_vals.push(1.0f32);
            clean_obs.push(v);
            valid_count += 1;
        } else {
            mask_vals.push(0.0f32);
            clean_obs.push(0.0f32);
        }
    }
    if valid_count < 2 {
        return Tensor::zeros((), candle_core::DType::F32, sim.device());
    }

    let n = valid_count as f64;
    let mask = Tensor::new(mask_vals.as_slice(), sim.device())?;
    let obs_clean = Tensor::new(clean_obs.as_slice(), sim.device())?;
    let sim_masked = sim.mul(&mask)?;

    let mean_s = (sim_masked.sum_all()? / n)?;
    let mean_o = (obs_clean.sum_all()? / n)?;

    let s_diff = sim.broadcast_sub(&mean_s)?.mul(&mask)?;
    let o_diff = obs_clean.broadcast_sub(&mean_o)?.mul(&mask)?;

    let cov = s_diff.mul(&o_diff)?.sum_all()?;
    let var_s = s_diff.sqr()?.sum_all()?;
    let var_o = o_diff.sqr()?.sum_all()?;

    let eps = 1e-6f64;
    let prod = var_s.mul(&var_o)?;
    let denom_r = ((prod + eps)?.sqrt())?;
    let r = (&cov / &denom_r)?;

    let std_s = ((var_s / n)? + eps)?.sqrt()?;
    let std_o = ((var_o / n)? + eps)?.sqrt()?;
    let alpha = (std_s / std_o)?;
    let beta = (mean_s / (mean_o + eps)?)?;

    let term1 = (&r - 1.0)?.sqr()?;
    let term2 = (&alpha - 1.0)?.sqr()?;
    let term3 = (&beta - 1.0)?.sqr()?;

    let sum_sq = ((&term1 + &term2)? + &term3)?;
    (sum_sq + eps)?.sqrt()
}

/// Differentiable Neural-Physics Trainer in pure Rust.
pub struct DiffTrainer {
    pub model: DiffDripModel,
    pub varmap: VarMap,
    pub net: ParameterNet,
    pub device: Device,
}

impl DiffTrainer {
    pub fn new(
        model: DiffDripModel,
        in_features: usize,
        bounds_min: &[f32],
        bounds_max: &[f32],
        device: &Device,
    ) -> Result<Self> {
        if bounds_min.len() != DIFF_PARAM_NAMES.len() || bounds_max.len() != DIFF_PARAM_NAMES.len() {
            return Err(candle_core::Error::Msg(format!(
                "DiffTrainer expects exactly {} parameter bounds ({:?}), got min={}, max={}",
                DIFF_PARAM_NAMES.len(),
                DIFF_PARAM_NAMES,
                bounds_min.len(),
                bounds_max.len()
            )));
        }
        let varmap = VarMap::new();
        let net = ParameterNet::new(
            in_features,
            bounds_min.len(),
            bounds_min,
            bounds_max,
            &varmap,
            device,
        )?;

        Ok(Self {
            model,
            varmap,
            net,
            device: device.clone(),
        })
    }

    /// Return the 8 parameter slot names predicted by `ParameterNet`.
    pub fn parameter_names(&self) -> Vec<String> {
        DIFF_PARAM_NAMES.iter().map(|s| (*s).to_string()).collect()
    }

    /// Train the neural network on multi-gauge observations using AdamW in pure Rust.
    /// - attributes: [N_hru, F]
    /// - precip_mm: [T, N_hru]
    /// - temp_c: [T, N_hru]
    /// - gauge_indices: list of reach indices (e.g. [2, 9] for Estill Fork & Woodville)
    /// - gauge_obs: list of 1D tensors [T]
    /// - gauge_weights: list of weights (e.g. [0.5, 0.5])
    pub fn train_multi_gauge(
        &mut self,
        attributes: &Tensor,
        precip_mm: &Tensor,
        temp_c: &Tensor,
        gauge_indices: &[usize],
        gauge_obs: &[Tensor],
        gauge_weights: &[f32],
        epochs: usize,
        lr: f64,
    ) -> Result<Vec<f32>> {
        if gauge_indices.len() != gauge_obs.len() || gauge_indices.len() != gauge_weights.len() {
            return Err(candle_core::Error::Msg(format!(
                "Mismatched gauge slice lengths: indices={}, obs={}, weights={}",
                gauge_indices.len(),
                gauge_obs.len(),
                gauge_weights.len()
            )));
        }
        let n_reach = self.model.network.downstream.len();
        for &r_idx in gauge_indices {
            if r_idx >= n_reach {
                return Err(candle_core::Error::Msg(format!(
                    "Gauge reach index {r_idx} out of bounds ({n_reach} reaches)"
                )));
            }
        }
        let params_adam = ParamsAdamW {
            lr,
            weight_decay: 1e-4,
            ..Default::default()
        };
        let mut opt = AdamW::new(self.varmap.all_vars(), params_adam)?;

        let mut loss_history = Vec::with_capacity(epochs);

        for _ep in 0..epochs {
            // Forward through Neural Network: attributes -> physical parameters
            let params = self.net.forward(attributes)?;

            // Forward through Differentiable Hydrology Physics Engine
            let sim_flows = self.model.forward(precip_mm, temp_c, &params)?;

            // Multi-gauge loss
            let mut total_loss = Tensor::zeros((), candle_core::DType::F32, &self.device)?;

            for (i, &r_idx) in gauge_indices.iter().enumerate() {
                let sim_gauge = sim_flows.narrow(1, r_idx, 1)?.squeeze(1)?;
                let obs_gauge = &gauge_obs[i];
                let weight = gauge_weights[i] as f64;

                let l_kge = differentiable_kge_loss(&sim_gauge, obs_gauge)?;
                total_loss = (&total_loss + &(l_kge * weight)?)?;
            }

            // Backpropagate exact gradients
            opt.backward_step(&total_loss)?;

            let l_val = total_loss.to_scalar::<f32>()?;
            loss_history.push(l_val);
        }

        Ok(loss_history)
    }

    /// Predict optimal physical parameters using the trained neural network
    pub fn predict_parameters(&self, attributes: &Tensor) -> Result<Tensor> {
        self.net.forward(attributes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelConfig;
    use crate::network::ReachNetwork;

    #[test]
    fn test_diff_trainer_loss_decreases() -> Result<()> {
        let dev = Device::Cpu;
        let downstream = vec![Some(1), None];
        let hru_to_reach = vec![(0, 1.0), (1, 1.0)];
        let net = ReachNetwork::new(downstream, hru_to_reach).unwrap();

        let areas = [500_000.0f32, 500_000.0f32];
        let lengths = [5000.0f32, 5000.0f32];
        let slopes = [0.001f32, 0.001f32];
        let model = DiffDripModel::new(ModelConfig::default(), net, &areas, &lengths, &slopes, 86400.0, &dev)?;

        let bounds_min = [2.0f32, 0.05f32, 0.1f32, 0.3f32, 0.01f32, 0.10f32, 0.05f32, 0.0005f32];
        let bounds_max = [15.0f32, 0.70f32, 2.0f32, 0.98f32, 0.15f32, 0.95f32, 0.50f32, 0.015f32];

        let mut trainer = DiffTrainer::new(model, 3, &bounds_min, &bounds_max, &dev)?;

        // Synthetic static attributes [N_hru=2, F=3]
        let attrs = Tensor::new(&[[1.0f32, 0.5f32, 500.0f32], [2.0f32, 0.3f32, 300.0f32]], &dev)?;
        // Synthetic forcings [T=10, N_hru=2]
        let p = Tensor::new(&[[15.0f32, 15.0f32]; 10], &dev)?;
        let t = Tensor::new(&[[14.0f32, 14.0f32]; 10], &dev)?;

        // Target observations [T=10]
        let obs_outlet = Tensor::new(&[5.0f32, 12.0f32, 18.0f32, 14.0f32, 8.0f32, 6.0f32, 5.0f32, 4.5f32, 4.0f32, 3.8f32], &dev)?;

        let history = trainer.train_multi_gauge(
            &attrs,
            &p,
            &t,
            &[1],
            &[obs_outlet],
            &[1.0],
            10,
            0.05,
        )?;

        assert_eq!(history.len(), 10);
        println!("Training loss history: {:?}", history);
        assert!(history.last().unwrap() < history.first().unwrap());

        Ok(())
    }
}

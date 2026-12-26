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

use candle_core::{Device, Error as CandleError, Result, Tensor};

use super::smooth::{smooth_bucket_step, smooth_gate, softmin, softplus};
use crate::config::{
    BaseflowOption, CanopyOption, GroundwaterOption, InfiltrationOption, LateralGwOption,
    ModelConfig, PercolationOption, RoutingOption, SnowOption, StreamAquiferOption,
    TransformOption,
};
use crate::network::ReachNetwork;

/// Canonical 8-column parameter names expected by `DiffDripModel` (`δ-drip`).
pub const DIFF_PARAM_NAMES: [&str; 8] = [
    "canopy_max_storage_mm",
    "infil_param",
    "perc_rate",
    "baseflow_rate",
    "gw_k_matrix",
    "gw_k_conduit",
    "karst_exchange_k",
    "routing_k",
];

/// Bounded differentiable hydrological surrogate (`δ-drip`) executing on Candle tensors.
///
/// Note: Rain/snow partitioning and PET demand use smooth temperature gates (`smooth_gate`
/// and `softplus`) across all `rain_snow` and `et` configurations so gradients remain finite.
pub struct DiffDripModel {
    pub config: ModelConfig,
    pub network: ReachNetwork,
    pub subbasin_areas_m2: Tensor, // [N_hru]
    pub reach_lengths_m: Tensor,   // [N_reach]
    pub reach_slopes: Tensor,      // [N_reach]
    pub dt_seconds: f64,
    pub device: Device,
}

impl DiffDripModel {
    /// Validate that `config` and `network` use only stages supported by the `δ-drip` surrogate.
    pub fn validate_config(config: &ModelConfig, network: &ReachNetwork) -> Result<()> {
        if network.overland_downstream.is_some() {
            return Err(CandleError::Msg(
                "DiffDripModel does not support D8 overland routing cascades".to_string(),
            ));
        }
        match config.canopy {
            CanopyOption::Bucket | CanopyOption::Rutter => {}
            other => {
                return Err(CandleError::Msg(format!(
                    "Unsupported canopy option in DiffDripModel: {other:?}"
                )))
            }
        }
        match config.snow {
            SnowOption::TempIndex | SnowOption::TempIndexRad => {}
            other => {
                return Err(CandleError::Msg(format!(
                    "Unsupported snow option in DiffDripModel: {other:?}"
                )))
            }
        }
        match config.infiltration {
            InfiltrationOption::VicVariableInfiltration
            | InfiltrationOption::GreenAmpt
            | InfiltrationOption::CurveNumber => {}
            other => {
                return Err(CandleError::Msg(format!(
                    "Unsupported infiltration option in DiffDripModel: {other:?}"
                )))
            }
        }
        match config.percolation {
            PercolationOption::BrooksCorey
            | PercolationOption::VanGenuchten
            | PercolationOption::LinearBucket => {}
            other => {
                return Err(CandleError::Msg(format!(
                    "Unsupported percolation option in DiffDripModel: {other:?}"
                )))
            }
        }
        match config.baseflow {
            BaseflowOption::Arno
            | BaseflowOption::Topmodel
            | BaseflowOption::LinearReservoir
            | BaseflowOption::PowerLaw => {}
            other => {
                return Err(CandleError::Msg(format!(
                    "Unsupported baseflow option in DiffDripModel: {other:?}"
                )))
            }
        }
        if config.transform != TransformOption::Passthrough {
            return Err(CandleError::Msg(format!(
                "Unsupported transform option in DiffDripModel: {:?} (expected Passthrough)",
                config.transform
            )));
        }
        match config.groundwater {
            GroundwaterOption::KarstDualPorosity
            | GroundwaterOption::UnconfinedWaterTable
            | GroundwaterOption::LinearReservoir
            | GroundwaterOption::NonlinearPowerLaw
            | GroundwaterOption::Passive => {}
            other => {
                return Err(CandleError::Msg(format!(
                    "Unsupported groundwater option in DiffDripModel: {other:?}"
                )))
            }
        }
        if config.lateral_gw != LateralGwOption::Isolated {
            return Err(CandleError::Msg(format!(
                "Unsupported lateral_gw option in DiffDripModel: {:?} (expected Isolated)",
                config.lateral_gw
            )));
        }
        if config.stream_aquifer != StreamAquiferOption::OneWayGaining {
            return Err(CandleError::Msg(format!(
                "Unsupported stream_aquifer option in DiffDripModel: {:?} (expected OneWayGaining)",
                config.stream_aquifer
            )));
        }
        match config.routing {
            RoutingOption::MuskingumCunge
            | RoutingOption::KinematicWave
            | RoutingOption::ImpulseResponse
            | RoutingOption::LumpedLag => {}
            other => {
                return Err(CandleError::Msg(format!(
                    "Unsupported routing option in DiffDripModel: {other:?}"
                )))
            }
        }
        Ok(())
    }

    pub fn new(
        config: ModelConfig,
        network: ReachNetwork,
        subbasin_areas_m2: &[f32],
        reach_lengths_m: &[f32],
        reach_slopes: &[f32],
        dt_seconds: f64,
        device: &Device,
    ) -> Result<Self> {
        Self::validate_config(&config, &network)?;
        let areas = Tensor::new(subbasin_areas_m2, device)?;
        let lengths = Tensor::new(reach_lengths_m, device)?;
        let slopes = Tensor::new(reach_slopes, device)?;

        Ok(Self {
            config,
            network,
            subbasin_areas_m2: areas,
            reach_lengths_m: lengths,
            reach_slopes: slopes,
            dt_seconds,
            device: device.clone(),
        })
    }

    /// Forward simulation over time:
    /// - precip_mm: Tensor [T, N_hru]
    /// - temp_c: Tensor [T, N_hru]
    /// - params: Tensor [N_hru, 8]
    /// Returns simulated reach streamflow Tensor of shape [T, N_reach] with complete autograd tape.
    pub fn forward(
        &self,
        precip_mm: &Tensor,
        temp_c: &Tensor,
        params: &Tensor,
    ) -> Result<Tensor> {
        let t_steps = precip_mm.dim(0)?;
        let n_hru = precip_mm.dim(1)?;
        let n_reach = self.network.downstream.len();
        let dt = self.dt_seconds;

        // Unpack all 8 parameter columns [N_hru]
        let p_canopy_cap = params.narrow(1, 0, 1)?.squeeze(1)?;    // col 0: canopy_max_storage_mm
        let p_infil = params.narrow(1, 1, 1)?.squeeze(1)?;         // col 1: infil_param
        let p_perc_rate = params.narrow(1, 2, 1)?.squeeze(1)?;     // col 2: perc_rate
        let p_baseflow_rate = params.narrow(1, 3, 1)?.squeeze(1)?; // col 3: baseflow_rate
        let p_k_matrix = params.narrow(1, 4, 1)?.squeeze(1)?;      // col 4: gw_k_matrix
        let p_k_conduit = params.narrow(1, 5, 1)?.squeeze(1)?;     // col 5: gw_k_conduit
        let p_k_ex = params.narrow(1, 6, 1)?.squeeze(1)?;          // col 6: karst_exchange_k
        let p_routing_k = params.narrow(1, 7, 1)?.squeeze(1)?;     // col 7: routing_k

        // Initial state tensors [N_hru] (winter equilibrium conditions)
        let mut canopy_s = Tensor::zeros(n_hru, candle_core::DType::F32, &self.device)?;
        let mut swe = Tensor::zeros(n_hru, candle_core::DType::F32, &self.device)?;
        let mut soil_s = Tensor::full(55.0f32, n_hru, &self.device)?;
        let mut gw_conduit = Tensor::full(2.0f32, n_hru, &self.device)?;
        let mut gw_matrix = Tensor::full(15.0f32, n_hru, &self.device)?;

        // Reach states [N_reach]
        let mut reach_prev_outflow = Tensor::full(0.1f32, n_reach, &self.device)?;

        let mut time_reach_flows = Vec::with_capacity(t_steps);

        for t in 0..t_steps {
            let p_t = precip_mm.get(t)?;
            let temp_t = temp_c.get(t)?;
            let dt_frac = dt / 86400.0;

            // 1. Differentiable Rain / Snow Partitioning (before liquid canopy interception)
            let rain_gate = smooth_gate(&temp_t, 0.5, 0.8)?;
            let rainfall = p_t.mul(&rain_gate)?;
            let snow_frac = (1.0 - &rain_gate)?;
            let snowfall = p_t.mul(&snow_frac)?;

            // 2. Differentiable Canopy Interception & Throughfall (liquid rainfall only)
            let (canopy_s_accum, throughfall) = match self.config.canopy {
                CanopyOption::Bucket => {
                    smooth_bucket_step(&canopy_s, &rainfall, &p_canopy_cap, 0.5)?
                }
                CanopyOption::Rutter => {
                    let direct_tf = (&rainfall * 0.15)?;
                    let intercepted = (&rainfall * 0.85)?;
                    let total = (&canopy_s + &intercepted)?;
                    let drain_pot = softplus(&(&total - &p_canopy_cap)?, 0.5)?;
                    let drainage = softmin(&(drain_pot * 0.70)?, &total, 0.5)?;
                    let new_s = (&total - &drainage)?;
                    let total_tf = (direct_tf + drainage)?;
                    (new_s, total_tf)
                }
                _ => unreachable!(),
            };

            // Differentiable Evapotranspiration demand
            let pet = (softplus(&temp_t, 0.5)? * (0.28 * dt_frac))?;
            let canopy_evap = softmin(&pet, &canopy_s_accum, 0.5)?;
            canopy_s = (&canopy_s_accum - &canopy_evap)?;
            let pet_rem = (&pet - &canopy_evap)?;

            // 3. Differentiable Snow Accumulation & Melt
            let swe_accum = (&swe + &snowfall)?;
            let temp_diff = (&temp_t - 0.5)?;
            let melt_pot = match self.config.snow {
                SnowOption::TempIndex => {
                    let k_t = 3.5 * dt_frac;
                    (softplus(&temp_diff, 0.8)? * k_t)?
                }
                SnowOption::TempIndexRad => {
                    let k_t = 3.5 * dt_frac;
                    let k_rad = 0.015 * dt_frac;
                    let t_term = (softplus(&temp_diff, 0.8)? * k_t)?;
                    let r_term = (softplus(&temp_diff, 0.5)? * k_rad)?;
                    (t_term + r_term)?
                }
                _ => unreachable!(),
            };
            let actual_melt = softmin(&melt_pot, &swe_accum, 0.8)?;
            swe = (&swe_accum - &actual_melt)?;
            let liquid_in = (&throughfall + &actual_melt)?;

            // 3. Differentiable Infiltration & Surface Runoff
            let (surface_runoff, infil) = match self.config.infiltration {
                InfiltrationOption::VicVariableInfiltration => {
                    let soil_max = 180.0f64;
                    let s_frac = (&soil_s / soil_max)?.clamp(0.02, 0.98)?;
                    let one_minus_s = (1.0 - &s_frac)?;
                    let log_term = one_minus_s.log()?;
                    let pow_term = (log_term.mul(&p_infil)?).exp()?;
                    let vic_runoff_frac = (1.0 - &pow_term)?.clamp(0.03, 0.95)?;

                    let s_runoff = liquid_in.mul(&vic_runoff_frac)?;
                    let inf = (&liquid_in - &s_runoff)?;
                    (s_runoff, inf)
                }
                InfiltrationOption::GreenAmpt => {
                    let ksat = (&p_infil * 30.0)?;
                    let deficit = softplus(&(100.0 - &soil_s)?, 0.5)?;
                    let suction_term = ((&deficit * 0.02)? + 1.0)?;
                    let f_cap = (&ksat.mul(&suction_term)? * dt_frac)?;
                    let s_runoff = softplus(&(&liquid_in - &f_cap)?, 0.5)?;
                    let s_runoff = softmin(&s_runoff, &liquid_in, 0.5)?;
                    let inf = (&liquid_in - &s_runoff)?;
                    (s_runoff, inf)
                }
                InfiltrationOption::CurveNumber => {
                    let s_cn = ((&p_infil * 200.0)? + 10.0)?;
                    let ia = (&s_cn * 0.2)?;
                    let p_minus_ia = softplus(&(&liquid_in - &ia)?, 0.5)?;
                    let denom = ((&p_minus_ia + &s_cn)? + 1.0)?;
                    let s_runoff = softmin(&p_minus_ia.sqr()?.div(&denom)?, &liquid_in, 0.5)?;
                    let inf = (&liquid_in - &s_runoff)?;
                    (s_runoff, inf)
                }
                _ => unreachable!(),
            };
            let soil_s_accum = (&soil_s + &infil)?;

            // Soil Evaporation & Transpiration
            let soil_avail = softplus(&(&soil_s_accum - 15.0)?, 0.5)?;
            let trans_demand = (&pet_rem * 0.70)?;
            let soil_aet = softmin(&trans_demand, &soil_avail, 0.5)?;
            let soil_s_post_et = (&soil_s_accum - &soil_aet)?;

            // 4. Differentiable Vadose Percolation (col 2: p_perc_rate)
            let actual_perc = match self.config.percolation {
                PercolationOption::BrooksCorey | PercolationOption::VanGenuchten => {
                    let drainable_soil = softplus(&(&soil_s_post_et - 40.0)?, 0.5)?;
                    let se = (&drainable_soil / 120.0)?.clamp(0.01, 1.0)?;
                    let perc_rate = (se.powf(2.0)?.mul(&p_perc_rate)? * (20.0 * dt_frac))?;
                    softmin(&perc_rate, &drainable_soil, 0.5)?
                }
                PercolationOption::LinearBucket => {
                    let drainable_soil = softplus(&(&soil_s_post_et - 40.0)?, 0.5)?;
                    let drain_factor = ((&p_perc_rate * dt_frac)? * 5.0)?;
                    softmin(&drainable_soil, &drain_factor, 0.5)?
                }
                _ => unreachable!(),
            };
            let soil_after_perc = (&soil_s_post_et - &actual_perc)?;

            // Vadose Baseflow / Interflow (col 3: p_baseflow_rate)
            let vadose_interflow = match self.config.baseflow {
                BaseflowOption::Arno => {
                    let interflow_avail = softplus(&(&soil_after_perc - 50.0)?, 0.5)?;
                    let pot = (interflow_avail.mul(&p_baseflow_rate)? * (0.08 * dt_frac))?;
                    softmin(&pot, &interflow_avail, 0.5)?
                }
                BaseflowOption::Topmodel => {
                    let deficit = softplus(&(120.0 - &soil_after_perc)?, 0.5)?;
                    let exp_term = (deficit * -0.03)?.exp()?;
                    let pot = (exp_term.mul(&p_baseflow_rate)? * (6.0 * dt_frac))?;
                    softmin(&pot, &soil_after_perc, 0.5)?
                }
                BaseflowOption::LinearReservoir | BaseflowOption::PowerLaw => {
                    let interflow_avail = softplus(&(&soil_after_perc - 40.0)?, 0.5)?;
                    let pot = (interflow_avail.mul(&p_baseflow_rate)? * (0.06 * dt_frac))?;
                    softmin(&pot, &interflow_avail, 0.5)?
                }
                _ => unreachable!(),
            };
            let soil_after_interflow = (&soil_after_perc - &vadose_interflow)?;
            // Smooth spill if soil storage exceeds 250 mm (no silent mass truncation)
            let soil_spill = softplus(&(&soil_after_interflow - 250.0)?, 0.5)?;
            soil_s = (&soil_after_interflow - &soil_spill)?;

            // 5. Differentiable Groundwater & Aquifers (cols 4, 5, 6: p_k_matrix, p_k_conduit, p_k_ex)
            let (q_gw, conduit_next, matrix_next) = match self.config.groundwater {
                GroundwaterOption::KarstDualPorosity => {
                    let conduit_in = (&actual_perc * 0.30)?;
                    let matrix_in = (&actual_perc * 0.70)?;
                    let gw_conduit_accum = (&gw_conduit + &conduit_in)?;
                    let gw_matrix_accum = (&gw_matrix + &matrix_in)?;

                    let diff_m_c = softplus(&(&gw_matrix_accum - &gw_conduit_accum)?, 0.5)?;
                    let ex_pot = diff_m_c.mul(&(&p_k_ex * dt_frac)?)?;
                    let ex_flux = softmin(&ex_pot, &gw_matrix_accum, 0.5)?;

                    let c_post_ex = (&gw_conduit_accum + &ex_flux)?;
                    let m_post_ex = (&gw_matrix_accum - &ex_flux)?;

                    let q_c = softmin(&c_post_ex.mul(&(&p_k_conduit * dt_frac)?)?, &c_post_ex, 0.5)?;
                    let q_m = softmin(&m_post_ex.mul(&(&p_k_matrix * dt_frac)?)?, &m_post_ex, 0.5)?;

                    let c_next = (&c_post_ex - &q_c)?;
                    let m_next = (&m_post_ex - &q_m)?;
                    let total_q = (&q_c + &q_m)?;
                    (total_q, c_next, m_next)
                }
                GroundwaterOption::UnconfinedWaterTable | GroundwaterOption::LinearReservoir => {
                    let gw_accum = (&gw_matrix + &actual_perc)?;
                    let eff_k = ((&p_k_matrix + (&p_k_conduit * 0.05)?)? + (&p_k_ex * 0.05)?)?;
                    let q_pot = gw_accum.mul(&(&eff_k * dt_frac)?)?;
                    let q_drain = softmin(&q_pot, &gw_accum, 0.5)?;
                    let m_next = (&gw_accum - &q_drain)?;
                    (q_drain, gw_conduit.clone(), m_next)
                }
                GroundwaterOption::NonlinearPowerLaw => {
                    let gw_accum = (&gw_matrix + &actual_perc)?;
                    let s_norm = (&gw_accum / 100.0)?.clamp(0.01, 5.0)?;
                    let eff_k = ((&p_k_matrix + (&p_k_conduit * 0.05)?)? + (&p_k_ex * 0.05)?)?;
                    let q_pot = ((s_norm.powf(1.5)?).mul(&eff_k)? * (10.0 * dt_frac))?;
                    let q_drain = softmin(&q_pot, &gw_accum, 0.5)?;
                    let m_next = (&gw_accum - &q_drain)?;
                    (q_drain, gw_conduit.clone(), m_next)
                }
                GroundwaterOption::Passive => {
                    (actual_perc.clone(), gw_conduit.clone(), gw_matrix.clone())
                }
                _ => unreachable!(),
            };
            gw_conduit = conduit_next;
            gw_matrix = matrix_next;

            // Total lateral runoff depth in mm per HRU (including smooth soil spill)
            let total_hru_q_mm = ((((&surface_runoff + &soil_spill)? + &q_gw)? + &vadose_interflow))?;

            // Convert HRU depth mm -> volume rate m³/s: (mm * 1e-3 * area) / dt
            let total_hru_q_m3_s = ((total_hru_q_mm.mul(&self.subbasin_areas_m2)? * 1e-3)? / dt)?;

            // 6. Channel Reach Routing in Topological Level-Set Order (col 7: p_routing_k)
            let mut reach_inflows_vec =
                vec![Tensor::zeros(1, candle_core::DType::F32, &self.device)?; n_reach];
            let mut reach_k_sum =
                vec![Tensor::zeros(1, candle_core::DType::F32, &self.device)?; n_reach];
            let mut reach_k_count = vec![0usize; n_reach];

            // Map HRU lateral inflows (weighted) and accumulate routing_k per reach
            for (hru_idx, &(reach_idx, weight)) in self.network.hru_to_reach.iter().enumerate() {
                let hru_flow = (total_hru_q_m3_s.narrow(0, hru_idx, 1)? * weight)?;
                reach_inflows_vec[reach_idx] = (&reach_inflows_vec[reach_idx] + &hru_flow)?;
                let hru_k = p_routing_k.narrow(0, hru_idx, 1)?;
                reach_k_sum[reach_idx] = (&reach_k_sum[reach_idx] + &hru_k)?;
                reach_k_count[reach_idx] += 1;
            }
            let mean_routing_k = (p_routing_k.sum_all()? / (n_hru.max(1) as f64))?.unsqueeze(0)?;
            let mut reach_k_vec = Vec::with_capacity(n_reach);
            for r_idx in 0..n_reach {
                if reach_k_count[r_idx] > 0 {
                    reach_k_vec.push((&reach_k_sum[r_idx] / (reach_k_count[r_idx] as f64))?);
                } else {
                    reach_k_vec.push(mean_routing_k.clone());
                }
            }

            let mut reach_outflows_vec =
                vec![Tensor::zeros(1, candle_core::DType::F32, &self.device)?; n_reach];

            for level in &self.network.level_sets {
                for &r_idx in level {
                    let in_flow = &reach_inflows_vec[r_idx];
                    let prev_out = reach_prev_outflow.narrow(0, r_idx, 1)?;
                    let r_len_km = (self.reach_lengths_m.narrow(0, r_idx, 1)? / 10_000.0)?
                        .clamp(0.1, 20.0)?;
                    let r_slope = self.reach_slopes.narrow(0, r_idx, 1)?.clamp(1e-4, 0.2)?;
                    let geom_scale = (r_slope.sqrt()? / &r_len_km)?;
                    let base_w = match self.config.routing {
                        RoutingOption::KinematicWave => 0.80f64,
                        _ => 0.65f64,
                    };
                    let w_in = ((&reach_k_vec[r_idx].mul(&geom_scale)? * 25.0)? + base_w)?
                        .clamp(0.15, 0.95)?;
                    let w_prev = (1.0 - &w_in)?;

                    // Mass-conserving convex combination: w_in + w_prev == 1.0
                    let q_out = (in_flow.mul(&w_in)? + prev_out.mul(&w_prev)?)?;
                    reach_outflows_vec[r_idx] = q_out.clone();

                    // Transfer outflow to downstream reach if connected
                    if let Some(down_idx) = self.network.downstream[r_idx] {
                        reach_inflows_vec[down_idx] = (&reach_inflows_vec[down_idx] + &q_out)?;
                    }
                }
            }

            // Concatenate all reach outflows for timestep t into [N_reach]
            let reach_flows_t = Tensor::cat(&reach_outflows_vec, 0)?;
            reach_prev_outflow = reach_flows_t.clone();

            time_reach_flows.push(reach_flows_t.unsqueeze(0)?);
        }

        // Output shape [T, N_reach]
        Tensor::cat(&time_reach_flows, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn test_diff_engine_forward_and_autograd() -> Result<()> {
        let dev = Device::Cpu;

        let downstream = vec![Some(1), None];
        let hru_to_reach = vec![(0, 1.0), (1, 1.0)];
        let net = ReachNetwork::new(downstream, hru_to_reach).unwrap();

        let areas = [500_000.0f32, 500_000.0f32];
        let lengths = [5000.0f32, 5000.0f32];
        let slopes = [0.001f32, 0.001f32];

        let mut config = ModelConfig::default();
        config.groundwater = GroundwaterOption::KarstDualPorosity;
        let model = DiffDripModel::new(config, net.clone(), &areas, &lengths, &slopes, 86400.0, &dev)?;

        let t_steps = 5;
        let p = Tensor::new(&[[10.0f32, 10.0f32]; 5], &dev)?;
        let t = Tensor::new(&[[15.0f32, 15.0f32]; 5], &dev)?;

        let param_vals = [
            [8.0f32, 0.25f32, 0.5f32, 0.8f32, 0.05f32, 0.40f32, 0.20f32, 0.002f32],
            [8.0f32, 0.25f32, 0.5f32, 0.8f32, 0.05f32, 0.40f32, 0.20f32, 0.002f32],
        ];
        let params_var = candle_core::Var::from_tensor(&Tensor::new(&param_vals, &dev)?)?;

        let flows = model.forward(&p, &t, params_var.as_tensor())?;
        assert_eq!(flows.shape().dims(), &[t_steps, 2]);

        // Loss: sum of outlet flow
        let outlet_flow = flows.narrow(1, 1, 1)?.sum_all()?;
        let grads = outlet_flow.backward()?;

        let p_grad = grads.get(params_var.as_tensor()).expect("Missing parameter gradient!");
        let grad_cols = p_grad.abs()?.sum(0)?.to_vec1::<f32>()?;
        for (col, &g) in grad_cols.iter().enumerate() {
            assert!(g > 0.0, "Column {col} ({}) had zero gradient", DIFF_PARAM_NAMES[col]);
        }

        // Unsupported physics option must fail fast
        let bad_cfg = ModelConfig::from_preset(crate::config::ModelPreset::WflowSbm);
        assert!(DiffDripModel::new(bad_cfg, net, &areas, &lengths, &slopes, 86400.0, &dev).is_err());
        Ok(())
    }
}

use candle_core::{Device, Result, Tensor};

use super::smooth::{smooth_bucket_step, smooth_gate, softmin, softplus};
use crate::config::{
    BaseflowOption, CanopyOption, GroundwaterOption, InfiltrationOption, ModelConfig,
    PercolationOption, RoutingOption, SnowOption,
};
use crate::network::ReachNetwork;

/// Differentiable distributed hydrological model executing on Candle tensors.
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
    pub fn new(
        config: ModelConfig,
        network: ReachNetwork,
        subbasin_areas_m2: &[f32],
        reach_lengths_m: &[f32],
        reach_slopes: &[f32],
        dt_seconds: f64,
        device: &Device,
    ) -> Result<Self> {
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
    /// - params: Tensor [N_hru, P]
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

        // Unpack parameter columns [N_hru]
        let p_canopy_cap = params.narrow(1, 0, 1)?.squeeze(1)?;     // col 0
        let p_vic_b = params.narrow(1, 1, 1)?.squeeze(1)?;          // col 1
        let p_arno_d1 = params.narrow(1, 2, 1)?.squeeze(1)?;        // col 2
        let _p_arno_d2 = params.narrow(1, 3, 1)?.squeeze(1)?;       // col 3
        let p_k_matrix = params.narrow(1, 4, 1)?.squeeze(1)?;       // col 4
        let p_k_conduit = params.narrow(1, 5, 1)?.squeeze(1)?;      // col 5
        let _p_k_ex = params.narrow(1, 6, 1)?.squeeze(1)?;          // col 6
        let _p_conductance = params.narrow(1, 7, 1)?.squeeze(1)?;   // col 7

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

            // 1. Differentiable Canopy Interception & Throughfall
            let (canopy_s_accum, throughfall) = match self.config.canopy {
                CanopyOption::Bucket => {
                    smooth_bucket_step(&canopy_s, &p_t, &p_canopy_cap, 0.5)?
                }
                CanopyOption::Rutter => {
                    let direct_tf = (&p_t * 0.15)?;
                    let intercepted = (&p_t * 0.85)?;
                    let total = (&canopy_s + &intercepted)?;
                    let drain_pot = softplus(&(&total - &p_canopy_cap)?, 0.5)?;
                    let drainage = (drain_pot * 0.70)?;
                    let new_s = (&total - &drainage)?.clamp(0.0, 100.0)?;
                    let total_tf = (direct_tf + drainage)?;
                    (new_s, total_tf)
                }
            };

            // Differentiable Evapotranspiration demand
            let pet = (softplus(&temp_t, 0.5)? * (0.28 * dt_frac))?;
            let canopy_evap = softmin(&pet, &canopy_s_accum, 0.5)?;
            canopy_s = (&canopy_s_accum - &canopy_evap)?.clamp(0.0, 100.0)?;
            let pet_rem = (&pet - &canopy_evap)?;

            // 2. Differentiable Snow Accumulation & Melt
            let snow_gate = smooth_gate(&temp_t, 0.5, 0.8)?;
            let rain = throughfall.mul(&snow_gate)?;
            let snow_frac = (1.0 - &snow_gate)?;
            let snowfall = throughfall.mul(&snow_frac)?;
            let swe_accum = (&swe + &snowfall)?;

            let temp_diff = (&temp_t - 0.5)?;
            let melt_pot = match self.config.snow {
                SnowOption::TempIndex => {
                    let k_t = 3.5 * dt_frac;
                    (softplus(&temp_diff, 0.8)? * k_t)?
                }
                SnowOption::TempIndexRad | SnowOption::EnergyBalance2Layer => {
                    let k_t = 3.5 * dt_frac;
                    let k_rad = 0.015 * dt_frac;
                    let t_term = (softplus(&temp_diff, 0.8)? * k_t)?;
                    let r_term = (softplus(&temp_diff, 0.5)? * k_rad)?;
                    (t_term + r_term)?
                }
            };
            let actual_melt = softmin(&melt_pot, &swe_accum, 0.8)?;
            swe = (&swe_accum - &actual_melt)?;
            let liquid_in = (&rain + &actual_melt)?;

            // 3. Differentiable Infiltration & Surface Runoff
            let (surface_runoff, infil) = match self.config.infiltration {
                InfiltrationOption::VicVariableInfiltration | InfiltrationOption::Richards1DFiniteVol => {
                    let soil_max = 180.0f64;
                    let s_frac = (&soil_s / soil_max)?.clamp(0.02, 0.98)?;
                    let one_minus_s = (1.0 - &s_frac)?;
                    let log_term = one_minus_s.log()?;
                    let pow_term = (log_term.mul(&p_vic_b)?).exp()?;
                    let vic_runoff_frac = (1.0 - &pow_term)?.clamp(0.03, 0.95)?;

                    let s_runoff = liquid_in.mul(&vic_runoff_frac)?;
                    let inf = (&liquid_in - &s_runoff)?;
                    (s_runoff, inf)
                }
                InfiltrationOption::GreenAmpt => {
                    let ksat = (&p_vic_b * 30.0)?;
                    let deficit = softplus(&(100.0 - &soil_s)?, 0.5)?;
                    let suction_term = ((&deficit * 0.02)? + 1.0)?;
                    let f_cap = (&ksat.mul(&suction_term)? * dt_frac)?;
                    let s_runoff = softplus(&(&liquid_in - &f_cap)?, 0.5)?;
                    let inf = (&liquid_in - &s_runoff)?.clamp(0.0, 500.0)?;
                    (s_runoff, inf)
                }
                InfiltrationOption::CurveNumber => {
                    let s_cn = 100.0f64;
                    let ia = 20.0f64;
                    let p_minus_ia = softplus(&(&liquid_in - ia)?, 0.5)?;
                    let denom = ((&liquid_in - ia)? + s_cn)?.clamp(1.0, 1000.0)?;
                    let s_runoff = (p_minus_ia.sqr()?.div(&denom))?;
                    let inf = (&liquid_in - &s_runoff)?.clamp(0.0, 500.0)?;
                    (s_runoff, inf)
                }
            };
            let soil_s_accum = (&soil_s + &infil)?;

            // Soil Evaporation & Transpiration
            let soil_avail = softplus(&(&soil_s_accum - 15.0)?, 0.5)?;
            let trans_demand = (&pet_rem * 0.70)?;
            let soil_aet = softmin(&trans_demand, &soil_avail, 0.5)?;
            let soil_s_post_et = (&soil_s_accum - &soil_aet)?;

            // 4. Differentiable Vadose Percolation
            let actual_perc = match self.config.percolation {
                PercolationOption::BrooksCorey | PercolationOption::VanGenuchten => {
                    let drainable_soil = softplus(&(&soil_s_post_et - 40.0)?, 0.5)?;
                    let se = (&drainable_soil / 120.0)?.clamp(0.01, 1.0)?;
                    let perc_rate = (se.powf(2.0)? * (20.0 * dt_frac))?;
                    softmin(&perc_rate, &drainable_soil, 0.5)?
                }
                PercolationOption::LinearBucket => {
                    let drainable_soil = softplus(&(&soil_s_post_et - 40.0)?, 0.5)?;
                    let drain_factor = ((&p_arno_d1 * dt_frac)? * 0.25)?;
                    softmin(&drainable_soil, &drain_factor, 0.5)?
                }
            };
            soil_s = (&soil_s_post_et - &actual_perc)?.clamp(5.0, 250.0)?;

            // Vadose Baseflow / Interflow
            let vadose_interflow = match self.config.baseflow {
                BaseflowOption::Arno => {
                    let interflow_avail = softplus(&(&soil_s - 50.0)?, 0.5)?;
                    (interflow_avail * (0.05 * dt_frac))?
                }
                BaseflowOption::Topmodel => {
                    let deficit = softplus(&(120.0 - &soil_s)?, 0.5)?;
                    let exp_term = (deficit * -0.03)?.exp()?;
                    (exp_term * (4.0 * dt_frac))?
                }
                BaseflowOption::LinearReservoir | BaseflowOption::PowerLaw => {
                    let interflow_avail = softplus(&(&soil_s - 40.0)?, 0.5)?;
                    (interflow_avail * (0.04 * dt_frac))?
                }
            };
            soil_s = (&soil_s - &vadose_interflow)?.clamp(5.0, 250.0)?;

            // 5. Differentiable Groundwater & Aquifers
            let (q_gw, conduit_next, matrix_next) = match self.config.groundwater {
                GroundwaterOption::KarstDualPorosity => {
                    let conduit_in = (&actual_perc * 0.40)?;
                    let matrix_in = (&actual_perc * 0.60)?;
                    let gw_conduit_accum = (&gw_conduit + &conduit_in)?;
                    let gw_matrix_accum = (&gw_matrix + &matrix_in)?;

                    let q_c = gw_conduit_accum.mul(&(&p_k_conduit * dt_frac)?)?;
                    let q_m = gw_matrix_accum.mul(&(&p_k_matrix * dt_frac)?)?;

                    let c_next = (&gw_conduit_accum - &q_c)?.clamp(0.0, 200.0)?;
                    let m_next = (&gw_matrix_accum - &q_m)?.clamp(0.0, 500.0)?;
                    let total_q = (&q_c + &q_m)?;
                    (total_q, c_next, m_next)
                }
                GroundwaterOption::UnconfinedWaterTable | GroundwaterOption::LinearReservoir => {
                    let gw_accum = (&gw_matrix + &actual_perc)?;
                    let q_drain = gw_accum.mul(&(&p_k_matrix * dt_frac)?)?;
                    let m_next = (&gw_accum - &q_drain)?.clamp(0.0, 500.0)?;
                    (q_drain, gw_conduit.clone(), m_next)
                }
                GroundwaterOption::NonlinearPowerLaw => {
                    let gw_accum = (&gw_matrix + &actual_perc)?;
                    let s_norm = (&gw_accum / 100.0)?.clamp(0.01, 5.0)?;
                    let q_drain = ((s_norm.powf(1.5)?).mul(&p_k_matrix)? * (10.0 * dt_frac))?;
                    let m_next = (&gw_accum - &q_drain)?.clamp(0.0, 500.0)?;
                    (q_drain, gw_conduit.clone(), m_next)
                }
                GroundwaterOption::Passive => {
                    (actual_perc.clone(), gw_conduit.clone(), gw_matrix.clone())
                }
            };
            gw_conduit = conduit_next;
            gw_matrix = matrix_next;

            // Total lateral runoff depth in mm per HRU
            let total_hru_q_mm = (((&surface_runoff + &q_gw)? + &vadose_interflow))?;

            // Convert HRU depth mm -> volume rate m³/s: (mm * 1e-3 * area) / dt
            let total_hru_q_m3_s = ((total_hru_q_mm.mul(&self.subbasin_areas_m2)? * 1e-3)? / dt)?;

            // 6. Channel Reach Routing in Topological Level-Set Order
            let mut reach_inflows_vec = vec![Tensor::zeros(1, candle_core::DType::F32, &self.device)?; n_reach];

            // Map HRU lateral inflows to their assigned reaches
            for (hru_idx, &(reach_idx, _weight)) in self.network.hru_to_reach.iter().enumerate() {
                let hru_flow = total_hru_q_m3_s.narrow(0, hru_idx, 1)?;
                reach_inflows_vec[reach_idx] = (&reach_inflows_vec[reach_idx] + &hru_flow)?;
            }

            let mut reach_outflows_vec = vec![Tensor::zeros(1, candle_core::DType::F32, &self.device)?; n_reach];

            for level in &self.network.level_sets {
                for &r_idx in level {
                    let in_flow = &reach_inflows_vec[r_idx];
                    let prev_out = reach_prev_outflow.narrow(0, r_idx, 1)?;

                    let q_out = match self.config.routing {
                        RoutingOption::MuskingumCunge | RoutingOption::ImpulseResponse | RoutingOption::LumpedLag => {
                            let q_comb = ((in_flow * 0.70)? + (&prev_out * 0.30)?)?;
                            (&q_comb * 0.98)?
                        }
                        RoutingOption::KinematicWave => {
                            let q_comb = ((in_flow * 0.85)? + (&prev_out * 0.15)?)?;
                            (&q_comb * 0.99)?
                        }
                    };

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

        let config = ModelConfig::default();
        let model = DiffDripModel::new(config, net, &areas, &lengths, &slopes, 86400.0, &dev)?;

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
        let grad_sum = p_grad.abs()?.sum_all()?.to_scalar::<f32>()?;

        assert!(grad_sum > 0.0, "Gradient w.r.t parameters was zero: {grad_sum}");
        Ok(())
    }
}

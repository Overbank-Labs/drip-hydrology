use candle_core::{Device, Result, Tensor};

use super::smooth::{smooth_bucket_step, smooth_gate, softmin, softplus};
use crate::network::ReachNetwork;

/// Differentiable distributed hydrological model executing on Candle tensors.
pub struct DiffDripModel {
    pub network: ReachNetwork,
    pub subbasin_areas_m2: Tensor, // [N_hru]
    pub reach_lengths_m: Tensor,   // [N_reach]
    pub reach_slopes: Tensor,      // [N_reach]
    pub dt_seconds: f64,
    pub device: Device,
}

impl DiffDripModel {
    pub fn new(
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

        // Initial state tensors [N_hru]
        let mut canopy_s = Tensor::zeros(n_hru, candle_core::DType::F32, &self.device)?;
        let mut swe = Tensor::zeros(n_hru, candle_core::DType::F32, &self.device)?;
        let mut soil_s = Tensor::full(40.0f32, n_hru, &self.device)?;
        let mut gw_conduit = Tensor::full(1.0f32, n_hru, &self.device)?;
        let mut gw_matrix = Tensor::full(5.0f32, n_hru, &self.device)?;

        // Reach states [N_reach]
        let mut reach_storage = Tensor::full(1000.0f32, n_reach, &self.device)?;
        let mut reach_prev_outflow = Tensor::full(0.1f32, n_reach, &self.device)?;

        let mut time_reach_flows = Vec::with_capacity(t_steps);

        for t in 0..t_steps {
            let p_t = precip_mm.get(t)?;
            let temp_t = temp_c.get(t)?;

            // 1. Canopy Interception & Throughfall
            let (canopy_s_next, throughfall) =
                smooth_bucket_step(&canopy_s, &p_t, &p_canopy_cap, 0.5)?;
            canopy_s = canopy_s_next;

            // 2. Snow Accumulation & Melt
            let snow_gate = smooth_gate(&temp_t, 0.5, 0.8)?;
            let rain = throughfall.mul(&snow_gate)?;
            let snow_frac = (1.0 - &snow_gate)?;
            let snowfall = throughfall.mul(&snow_frac)?;

            let swe_accum = (&swe + &snowfall)?;
            let temp_diff = (&temp_t - 0.5)?;
            let melt_factor = 3.5f32 * (dt as f32 / 86400.0);
            let melt_pot = (softplus(&temp_diff, 0.8)? * (melt_factor as f64))?;
            let actual_melt = softmin(&melt_pot, &swe_accum, 0.8)?;
            swe = (&swe_accum - &actual_melt)?;

            let liquid_in = (&rain + &actual_melt)?;

            // 3. Infiltration & Runoff
            let soil_cap = ((&p_vic_b + 1.0)? * 180.0)?;
            let (soil_s_next, surface_runoff) =
                smooth_bucket_step(&soil_s, &liquid_in, &soil_cap, 0.5)?;
            soil_s = soil_s_next;

            // 4. Vadose Drainage & Deep Recharge
            let drainable_soil = softplus(&(&soil_s - 50.0)?, 0.5)?;
            let dt_frac = dt / 86400.0;
            let drain_factor = ((&p_arno_d1 * dt_frac)? * 0.1)?;
            let actual_perc = softmin(&drainable_soil, &drain_factor, 0.5)?;
            soil_s = (&soil_s - &actual_perc)?;

            // 5. Karst Dual-Porosity Aquifer (Conduit + Matrix)
            let conduit_in = (&actual_perc * 0.40)?;
            let matrix_in = (&actual_perc * 0.60)?;

            let gw_conduit_accum = (&gw_conduit + &conduit_in)?;
            let gw_matrix_accum = (&gw_matrix + &matrix_in)?;

            let q_conduit = gw_conduit_accum.mul(&(&p_k_conduit * dt_frac)?)?;
            let q_matrix = gw_matrix_accum.mul(&(&p_k_matrix * dt_frac)?)?;

            gw_conduit = (&gw_conduit_accum - &q_conduit)?;
            gw_matrix = (&gw_matrix_accum - &q_matrix)?;

            // Total lateral runoff depth in mm per HRU
            let total_hru_q_mm = ((&surface_runoff + &q_conduit)? + &q_matrix)?;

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
                    let r_storage = reach_storage.narrow(0, r_idx, 1)?;
                    let prev_out = reach_prev_outflow.narrow(0, r_idx, 1)?;

                    // Smooth linear storage routing: Q_out = (S + I*dt) / (K + dt/2)
                    let total_vol = (&r_storage + &(in_flow * dt)?)?;
                    let k_storage = 3600.0f32; // routing storage constant ~1 hr
                    let denom = k_storage + (dt as f32 * 0.5);
                    let q_out_tentative = (&total_vol / (denom as f64))?;

                    // Damped outflow to maintain continuous celerity
                    let q_out = ((&q_out_tentative * 0.6)? + (&prev_out * 0.4)?)?;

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

            // Update reach storage
            let reach_inflows_t = Tensor::cat(&reach_inflows_vec, 0)?;
            let d_vol = ((&reach_inflows_t - &reach_flows_t)? * dt)?;
            reach_storage = (&reach_storage + &d_vol)?.clamp(0.0, 1e9)?;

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

        let model = DiffDripModel::new(net, &areas, &lengths, &slopes, 86400.0, &dev)?;

        let t_steps = 5;
        let p = Tensor::new(&[[10.0f32, 10.0f32]; 5], &dev)?;
        let t = Tensor::new(&[[15.0f32, 15.0f32]; 5], &dev)?;

        // Parameters [N_hru=2, P=8] as leaf Var for autograd verification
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

        // Verify gradient w.r.t parameters exists and is non-zero
        let p_grad = grads.get(params_var.as_tensor()).expect("Missing parameter gradient!");
        let grad_sum = p_grad.abs()?.sum_all()?.to_scalar::<f32>()?;

        assert!(grad_sum > 0.0, "Gradient w.r.t parameters was zero: {grad_sum}");
        println!("Differentiable forward and backward passed! Total gradient norm: {grad_sum}");

        Ok(())
    }
}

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

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// A topological directed acyclic graph (DAG) representing a river network.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReachNetwork {
    /// Downstream reach index for each reach (None = outlet reach discharging from basin).
    pub downstream: Vec<Option<usize>>,
    /// Topologically sorted reach indices (upstream to downstream order).
    pub topo_order: Vec<usize>,
    /// Parallel level sets: reaches in level k have no mutual dependencies and can execute simultaneously.
    pub level_sets: Vec<Vec<usize>>,
    /// Mapping from HRU index to (reach_index, fraction_weight).
    pub hru_to_reach: Vec<(usize, f64)>,
    /// Optional cell-to-cell overland flow downstream receiver HRU index for each HRU.
    #[serde(default)]
    pub overland_downstream: Option<Vec<Option<usize>>>,
    /// Topologically sorted overland HRU indices (upslope to downslope order).
    #[serde(default)]
    pub overland_topo_order: Option<Vec<usize>>,
    /// Parallel overland level sets: HRUs in level k have no mutual run-on dependencies.
    #[serde(default)]
    pub overland_level_sets: Option<Vec<Vec<usize>>>,
}

impl ReachNetwork {
    /// Build and validate a reach network DAG from downstream connection pointers.
    /// Returns error string if cycles are detected or reach indices are out of bounds.
    pub fn new(
        downstream: Vec<Option<usize>>,
        hru_to_reach: Vec<(usize, f64)>,
    ) -> Result<Self, String> {
        let n = downstream.len();
        Self::new_with_diversions(downstream, vec![None; n], hru_to_reach)
    }

    /// Build and validate a reach network DAG including optional diversion edges.
    pub fn new_with_diversions(
        downstream: Vec<Option<usize>>,
        diversions: Vec<Option<usize>>,
        hru_to_reach: Vec<(usize, f64)>,
    ) -> Result<Self, String> {
        let n = downstream.len();

        // Validate bounds
        for (i, down) in downstream.iter().enumerate() {
            if let Some(target) = *down {
                if target >= n {
                    return Err(format!("Reach {i} points to out-of-bounds reach {target}"));
                }
                if target == i {
                    return Err(format!("Reach {i} points to itself (loop)"));
                }
            }
        }
        for (i, div) in diversions.iter().enumerate() {
            if let Some(target) = *div {
                if target >= n {
                    return Err(format!("Reach {i} diversion points to out-of-bounds reach {target}"));
                }
                if target == i {
                    return Err(format!("Reach {i} diversion points to itself (loop)"));
                }
            }
        }

        // Build in-degree and upstream adjacency
        let mut in_degree = vec![0; n];
        let mut upstreams = vec![Vec::new(); n];

        for (u, &down) in downstream.iter().enumerate() {
            if let Some(v) = down {
                in_degree[v] += 1;
                upstreams[v].push(u);
            }
        }
        for (u, &div) in diversions.iter().enumerate() {
            if let Some(v) = div {
                in_degree[v] += 1;
                upstreams[v].push(u);
            }
        }

        // Kahn's algorithm for topological sorting and level-set grouping
        let mut queue: VecDeque<(usize, usize)> = VecDeque::new(); // (reach_idx, level)
        for i in 0..n {
            if in_degree[i] == 0 {
                queue.push_back((i, 0));
            }
        }

        let mut topo_order = Vec::with_capacity(n);
        let mut level_map = vec![0; n];
        let mut max_level = 0;

        let mut in_degree_mut = in_degree.clone();

        while let Some((u, lvl)) = queue.pop_front() {
            topo_order.push(u);
            level_map[u] = lvl;
            max_level = max_level.max(lvl);

            let mut targets = Vec::new();
            if let Some(v) = downstream[u] {
                targets.push(v);
            }
            if let Some(w) = diversions.get(u).copied().flatten() {
                targets.push(w);
            }

            for v in targets {
                in_degree_mut[v] -= 1;
                if in_degree_mut[v] == 0 {
                    // Level is 1 + max level of all upstream parents
                    let parent_max_lvl = upstreams[v].iter().map(|&p| level_map[p]).max().unwrap_or(0);
                    queue.push_back((v, parent_max_lvl + 1));
                }
            }
        }

        if topo_order.len() != n {
            return Err("Cycle detected in river network DAG!".to_string());
        }

        // Group into sorted level sets (strictly ascending for safe disjoint parallel slices)
        let mut level_sets = vec![Vec::new(); max_level + 1];
        for i in 0..n {
            level_sets[level_map[i]].push(i);
        }
        for lvl in &mut level_sets {
            lvl.sort_unstable();
        }

        // Validate hru_to_reach indices and conservation weights (each HRU entry must sum to 1.0)
        for (hru_i, (reach_idx, weight)) in hru_to_reach.iter().enumerate() {
            if *reach_idx >= n {
                return Err(format!("HRU {hru_i} mapped to invalid reach index {reach_idx}"));
            }
            if (*weight - 1.0).abs() > 1e-6 {
                return Err(format!(
                    "HRU {hru_i} routing weight must equal 1.0 to conserve mass, got {weight}"
                ));
            }
        }

        Ok(Self {
            downstream,
            topo_order,
            level_sets,
            hru_to_reach,
            overland_downstream: None,
            overland_topo_order: None,
            overland_level_sets: None,
        })
    }

    /// Attach overland flow routing edges across HRU columns (e.g. D8 raster hillslope).
    /// Computes Kahn's topological order and parallel level sets, verifying the DAG has no cycles.
    pub fn with_overland_routing(
        mut self,
        overland_downstream: Vec<Option<usize>>,
    ) -> Result<Self, String> {
        let (topo_order, level_sets) = Self::compute_overland_dag(&overland_downstream)?;
        self.overland_downstream = Some(overland_downstream);
        self.overland_topo_order = Some(topo_order);
        self.overland_level_sets = Some(level_sets);
        Ok(self)
    }

    /// Compute topological order and strictly-ascending parallel level sets for an overland DAG.
    pub fn compute_overland_dag(
        overland_downstream: &[Option<usize>],
    ) -> Result<(Vec<usize>, Vec<Vec<usize>>), String> {
        let n = overland_downstream.len();
        let mut in_degree = vec![0usize; n];
        let mut upstreams = vec![Vec::new(); n];
        for (i, &down) in overland_downstream.iter().enumerate() {
            if let Some(target) = down {
                if target >= n {
                    return Err(format!("Overland cell {i} points to out-of-bounds cell {target}"));
                }
                if target == i {
                    return Err(format!("Overland cell {i} points to itself (loop)"));
                }
                in_degree[target] += 1;
                upstreams[target].push(i);
            }
        }

        let mut queue: VecDeque<(usize, usize)> = VecDeque::new();
        for i in 0..n {
            if in_degree[i] == 0 {
                queue.push_back((i, 0));
            }
        }

        let mut topo_order = Vec::with_capacity(n);
        let mut level_map = vec![0usize; n];
        let mut max_level = 0usize;
        while let Some((u, lvl)) = queue.pop_front() {
            topo_order.push(u);
            level_map[u] = lvl;
            max_level = max_level.max(lvl);
            if let Some(v) = overland_downstream[u] {
                in_degree[v] -= 1;
                if in_degree[v] == 0 {
                    let parent_max = upstreams[v]
                        .iter()
                        .map(|&p| level_map[p])
                        .max()
                        .unwrap_or(0);
                    queue.push_back((v, parent_max + 1));
                }
            }
        }

        if topo_order.len() != n {
            return Err("Cycle detected in overland flow network!".to_string());
        }

        let mut level_sets = vec![Vec::new(); max_level + 1];
        for i in 0..n {
            level_sets[level_map[i]].push(i);
        }
        for lvl in &mut level_sets {
            lvl.sort_unstable();
        }
        Ok((topo_order, level_sets))
    }

    /// Ensure reach and overland level sets are sorted, unique, and populated (e.g. after JSON load).
    pub fn ensure_level_sets(&mut self) -> Result<(), String> {
        for lvl in &mut self.level_sets {
            lvl.sort_unstable();
            lvl.dedup();
        }
        if let Some(ref ov_down) = self.overland_downstream {
            if self.overland_level_sets.is_none() {
                let (topo, levels) = Self::compute_overland_dag(ov_down)?;
                self.overland_topo_order = Some(topo);
                self.overland_level_sets = Some(levels);
            } else if let Some(ref mut ov_levels) = self.overland_level_sets {
                for lvl in ov_levels.iter_mut() {
                    lvl.sort_unstable();
                    lvl.dedup();
                }
            }
        }
        Ok(())
    }

    /// Single lumped catchment network (1 reach, 1 HRU).
    pub fn single_reach(num_hrus: usize) -> Self {
        let downstream = vec![None];
        let hru_to_reach = (0..num_hrus).map(|_| (0, 1.0)).collect();
        Self::new(downstream, hru_to_reach).unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dag_topological_and_levels() {
        // Tree: 0 -> 2, 1 -> 2, 2 -> 3 (outlet)
        let downstream = vec![Some(2), Some(2), Some(3), None];
        let hru_map = vec![(0, 1.0), (1, 1.0), (2, 1.0), (3, 1.0)];

        let net = ReachNetwork::new(downstream, hru_map).unwrap();
        assert_eq!(net.topo_order.len(), 4);
        assert_eq!(net.level_sets.len(), 3);
        // Level 0: [0, 1]
        assert!(net.level_sets[0].contains(&0));
        assert!(net.level_sets[0].contains(&1));
        // Level 1: [2]
        assert_eq!(net.level_sets[1], vec![2]);
        // Level 2: [3]
        assert_eq!(net.level_sets[2], vec![3]);
    }

    #[test]
    fn test_cycle_detection() {
        let downstream = vec![Some(1), Some(0)]; // Cycle!
        let hru_map = vec![(0, 1.0), (1, 1.0)];
        assert!(ReachNetwork::new(downstream, hru_map).is_err());
    }

    #[test]
    fn test_overland_level_sets() {
        // 0 -> 2, 1 -> 2, 2 -> 3, 3 -> None
        let net = ReachNetwork::single_reach(4)
            .with_overland_routing(vec![Some(2), Some(2), Some(3), None])
            .unwrap();
        let levels = net.overland_level_sets.as_ref().unwrap();
        assert_eq!(levels.len(), 3);
        assert_eq!(levels[0], vec![0, 1]);
        assert_eq!(levels[1], vec![2]);
        assert_eq!(levels[2], vec![3]);
    }
}

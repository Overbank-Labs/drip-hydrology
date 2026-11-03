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
}

impl ReachNetwork {
    /// Build and validate a reach network DAG from downstream connection pointers.
    /// Returns error string if cycles are detected or reach indices are out of bounds.
    pub fn new(
        downstream: Vec<Option<usize>>,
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

        // Build in-degree and upstream adjacency
        let mut in_degree = vec![0; n];
        let mut upstreams = vec![Vec::new(); n];

        for (u, &down) in downstream.iter().enumerate() {
            if let Some(v) = down {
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

            if let Some(v) = downstream[u] {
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

        // Group into level sets
        let mut level_sets = vec![Vec::new(); max_level + 1];
        for i in 0..n {
            level_sets[level_map[i]].push(i);
        }

        // Validate hru_to_reach
        for (reach_idx, weight) in &hru_to_reach {
            if *reach_idx >= n {
                return Err(format!("HRU mapped to invalid reach index {reach_idx}"));
            }
            if *weight < 0.0 {
                return Err(format!("Negative HRU-to-reach routing weight {weight}"));
            }
        }

        Ok(Self {
            downstream,
            topo_order,
            level_sets,
            hru_to_reach,
        })
    }

    /// Single lumped catchment network (1 reach, 1 HRU).
    pub fn single_reach(num_hrus: usize) -> Self {
        let downstream = vec![None];
        let hru_to_reach = (0..num_hrus).map(|_| (0, 1.0 / num_hrus as f64)).collect();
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
}

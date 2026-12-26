// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zero-heap load-warped geodesic solver (`LoadWarpedGeodesic`, `MAX_NODES <= 64`).
//!
//! Models effective wave speed slowed by local load `rho_i >= 0`:
//! `c_i(rho_i) = c_0 / sqrt(1 + kappa * rho_i)` (`c_0 > 0`, `kappa >= 0`),
//! and computes bounded-hop Bellman-Ford geodesic distances `d_g(src, dst; rho)`
//! in `O(|E| * H_max)` stack-only time.

use crate::CoreOpsError;

/// Directed or undirected weighted graph edge.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WarpedEdge {
    pub u: usize,
    pub v: usize,
    pub length: f64,
}

/// Stack-allocated load-warped geodesic computer (`MAX_NODES <= 64`).
#[derive(Clone, Copy, Debug)]
pub struct LoadWarpedGeodesic<const MAX_NODES: usize> {
    pub c_0: f64,
    pub kappa: f64,
}

impl<const MAX_NODES: usize> LoadWarpedGeodesic<MAX_NODES> {
    pub fn new(c_0: f64, kappa: f64) -> Result<Self, CoreOpsError> {
        if MAX_NODES == 0 || MAX_NODES > 64 {
            return Err(CoreOpsError::InvalidDimension);
        }
        if !c_0.is_finite() || !kappa.is_finite() || c_0 <= 0.0 || kappa < 0.0 {
            return Err(CoreOpsError::InvalidConfig);
        }
        Ok(Self { c_0, kappa })
    }

    /// Compute effective local propagation speed `c_i(rho_i) = c_0 / sqrt(1 + kappa * rho_i)`.
    #[inline]
    pub fn effective_speed(&self, load: f64) -> Result<f64, CoreOpsError> {
        if !load.is_finite() || load < 0.0 {
            return Err(CoreOpsError::InvalidConfig);
        }
        Ok(self.c_0 / libm::sqrt(1.0 + self.kappa * load))
    }

    /// Compute single-source bounded-hop geodesic travel times via Bellman-Ford.
    pub fn distances(
        &self,
        n_nodes: usize,
        edges: &[WarpedEdge],
        loads: &[f64],
        src: usize,
        max_hops: usize,
        out_dist: &mut [f64; MAX_NODES],
    ) -> Result<(), CoreOpsError> {
        if n_nodes == 0 || n_nodes > MAX_NODES || src >= n_nodes || loads.len() < n_nodes {
            return Err(CoreOpsError::InvalidDimension);
        }
        let mut slowness = [0.0f64; MAX_NODES];
        for i in 0..n_nodes {
            slowness[i] = 1.0 / self.effective_speed(loads[i])?;
        }
        for d in out_dist.iter_mut().take(n_nodes) {
            *d = f64::INFINITY;
        }
        out_dist[src] = 0.0;

        for _ in 0..max_hops {
            let mut updated = false;
            let mut next = *out_dist;
            for e in edges {
                if e.u >= n_nodes || e.v >= n_nodes {
                    return Err(CoreOpsError::InvalidDimension);
                }
                if !e.length.is_finite() || e.length < 0.0 {
                    return Err(CoreOpsError::InvalidConfig);
                }
                let avg_slow = 0.5 * (slowness[e.u] + slowness[e.v]);
                let w = e.length * avg_slow;
                if out_dist[e.u].is_finite() && out_dist[e.u] + w < next[e.v] {
                    next[e.v] = out_dist[e.u] + w;
                    updated = true;
                }
                if out_dist[e.v].is_finite() && out_dist[e.v] + w < next[e.u] {
                    next[e.u] = out_dist[e.v] + w;
                    updated = true;
                }
            }
            *out_dist = next;
            if !updated {
                break;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_warped_geodesic_prefers_unloaded_detour() {
        let g = LoadWarpedGeodesic::<8>::new(1.0, 8.0).unwrap();
        // Direct edge 0-2 length 1.0 passes through heavily loaded node 0/2 vs detour 0-1-2
        let edges = [
            WarpedEdge {
                u: 0,
                v: 3,
                length: 1.0,
            },
            WarpedEdge {
                u: 3,
                v: 2,
                length: 1.0,
            },
            WarpedEdge {
                u: 0,
                v: 1,
                length: 1.0,
            },
            WarpedEdge {
                u: 1,
                v: 2,
                length: 1.0,
            },
        ];
        // Node 3 heavily loaded (slow), node 1 unloaded (fast)
        let loads = [0.0, 0.0, 0.0, 10.0];
        let mut dist = [0.0f64; 8];
        g.distances(4, &edges, &loads, 0, 4, &mut dist).unwrap();
        assert!((dist[0]).abs() <= 1e-12);
        assert!((dist[2] - 2.0).abs() <= 1e-12);
        assert!(dist[3] > 3.0);

        // Fail-closed on negative load
        assert!(g.effective_speed(-0.1).is_err());
    }
}

//! Paper 83: Linear-Time `O(|V| + |E|)` Critical-Path Quotient Pruner for Lean 4 Proof DAGs.

use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyError {
    InvalidTargetNode,
    EdgeOutOfBounds,
}

/// Directed Acyclic Graph of theorem / lemma dependencies.
/// An edge `u -> v` means theorem `u` depends on lemma `v`.
#[derive(Clone, Debug)]
pub struct ProofDag {
    pub num_nodes: usize,
    pub deps: Vec<Vec<usize>>,
}

/// Quotient-pruned Proof DAG preserving soundness for `target_node`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrunedDag {
    pub target_node: usize,
    pub retained_nodes: Vec<usize>,
    pub retained_edges: Vec<(usize, usize)>,
}

/// Prune `dag` to the critical dependency cone reachable from `target` in `O(|V| + |E|)` time.
pub fn prune_critical_path_quotient(
    dag: &ProofDag,
    target: usize,
) -> Result<PrunedDag, VerifyError> {
    if target >= dag.num_nodes || dag.deps.len() != dag.num_nodes {
        return Err(VerifyError::InvalidTargetNode);
    }

    let mut visited = vec![false; dag.num_nodes];
    let mut queue = VecDeque::new();
    visited[target] = true;
    queue.push_back(target);

    let mut retained_edges = Vec::new();
    while let Some(u) = queue.pop_front() {
        for &v in &dag.deps[u] {
            if v >= dag.num_nodes {
                return Err(VerifyError::EdgeOutOfBounds);
            }
            retained_edges.push((u, v));
            if !visited[v] {
                visited[v] = true;
                queue.push_back(v);
            }
        }
    }

    let retained_nodes: Vec<usize> = visited
        .iter()
        .enumerate()
        .filter_map(|(i, &keep)| if keep { Some(i) } else { None })
        .collect();

    Ok(PrunedDag {
        target_node: target,
        retained_nodes,
        retained_edges,
    })
}

/// Export pruned Lean 4 Proof DAG to Graphviz DOT format (`#[cfg(feature = "proof-tools")]`).
#[cfg(feature = "proof-tools")]
pub fn to_dot(pruned: &PrunedDag) -> String {
    use std::fmt::Write as _;
    let mut out = String::from("digraph ProofDAG {\n");
    for &(u, v) in &pruned.retained_edges {
        let _ = writeln!(out, "  n{u} -> n{v};");
    }
    out.push_str("}\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pruner_preserves_critical_cone_and_drops_unrelated_branches() {
        // 0 (target) -> 1 -> 3; 0 -> 2; 4 -> 5 (dead branch unrelated to target 0)
        let dag = ProofDag {
            num_nodes: 6,
            deps: vec![vec![1, 2], vec![3], vec![], vec![], vec![5], vec![]],
        };
        let pruned = prune_critical_path_quotient(&dag, 0).unwrap();
        assert_eq!(pruned.retained_nodes, vec![0, 1, 2, 3]);
        assert_eq!(pruned.retained_edges, vec![(0, 1), (0, 2), (1, 3)]);
        assert!(!pruned.retained_nodes.contains(&4));
        assert!(!pruned.retained_nodes.contains(&5));
    }

    #[test]
    fn pruner_handles_large_chain_linear_time() {
        let n = 10_000;
        let mut deps = vec![Vec::new(); n];
        for (i, slot) in deps.iter_mut().enumerate().take(n - 1) {
            slot.push(i + 1);
        }
        let dag = ProofDag { num_nodes: n, deps };
        let pruned = prune_critical_path_quotient(&dag, 0).unwrap();
        assert_eq!(pruned.retained_nodes.len(), n);
        assert_eq!(pruned.retained_edges.len(), n - 1);
    }
}

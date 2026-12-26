// SPDX-License-Identifier: MIT OR Apache-2.0
//! `core-ops`: Pure-Rust `#![no_std]` (+ `alloc` opt-in) shared traits and matrix-free operators
//! for the `*Core` and `ICSO-Core` ecosystem (Papers 75, 78).

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod fisher_arrhenius;
pub mod gsor_sheaf;
pub mod h3_cell;
pub mod math_special;
pub mod maxent_iproj;
pub mod mfg_arrhenius_bid;
pub mod ot_fleet_arrh;
pub mod sem_pca_sheaf;
pub mod thermo_speed_limit;
pub mod tropical_arrhenius;
pub mod warped_metric;

/// Error variants for shared `#![no_std]` matrix-free & numerical kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoreOpsError {
    InvalidDimension,
    BufferTooSmall,
    NonHurwitz,
    SingularMatrix,
    NonConvergence,
    InvalidConfig,
    NumericalInstability,
}

/// Shared trait for matrix-free linear operators (`O(n)` / `O(n log n)` / `O(n^{1.5})`).
pub trait MatrixFreeOp {
    fn dim(&self) -> usize;
    fn matvec(&self, x: &[f64], out: &mut [f64]);
}

/// Shared trait for `L`-smooth scalar losses used in GSOR & Proximal-Woodbury ADMM.
pub trait SmoothLoss {
    fn value_grad(&self, y: f64, z: f64) -> (f64, f64);
    fn curvature_upper_bound(&self) -> f64;
}

/// Shared trait for tightened safety / conservation projections.
pub trait SafeProjection {
    fn project_in_place(
        &self,
        u_nom: &[f64],
        eps_fp: f64,
        u_out: &mut [f64],
    ) -> Result<(), CoreOpsError>;
}

/// Shared trait for Discrete-Gradient Average Vector Field (AVF) Port-Hamiltonian operators.
pub trait DiscreteGradientPhOp {
    fn energy(&self, z: &[f64]) -> f64;
    fn step_avf(
        &self,
        z_k: &[f64],
        u_k: &[f64],
        dt: f64,
        z_next: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), CoreOpsError>;
}

/// Pure-slice `#![no_std]` view of a sheaf CSR Laplacian operator.
pub trait SheafCsrView {
    fn n_nodes(&self) -> usize;
    fn row_ptr(&self) -> &[usize];
    fn col_idx(&self) -> &[usize];
    fn edge_weights(&self) -> &[f64];
    fn matvec_laplacian(&self, x: &[f64], out: &mut [f64]) -> Result<(), CoreOpsError>;
}

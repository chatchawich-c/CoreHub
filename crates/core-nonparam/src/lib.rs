#![cfg_attr(not(feature = "std"), no_std)]

#[cfg(feature = "std")]
extern crate std;

pub mod entanglement_rank;
pub mod logq_frame;
pub mod rank_eprocess;
pub mod tridiag_ops;

#[cfg(feature = "std")]
pub mod chatterjee;
#[cfg(feature = "std")]
pub mod eval_stats;
#[cfg(feature = "std")]
pub mod pw_ad;
#[cfg(feature = "std")]
pub mod theil_sen;

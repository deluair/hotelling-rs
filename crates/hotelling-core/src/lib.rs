//! # `hotelling-core`
//!
//! Pure base Rust library for energy and natural resource economics:
//!
//! - [`hotelling`]: Hotelling (1931) exhaustible resource extraction with
//!   constant and stock-dependent extraction costs (analytical closed-form,
//!   discrete-time Bellman VFI, and Chebyshev collocation).
//! - [`pindyck`]: Pindyck (1978) joint optimal extraction and reserve exploration
//!   (4D Pontryagin BVP shooting and 2D tensor-product Chebyshev Bellman VFI).
//! - [`real_options`]: Dixit-Pindyck (1994) exact analytical GBM real options
//!   (entry, abandonment, Dixit 1989 entry/exit hysteresis, and full 4-trigger
//!   entry/mothball/reactivate/abandon hysteresis).
//! - [`pde`]: Crank-Nicolson free-boundary PDE solvers (Brennan-Schwartz direct
//!   tridiagonal LCP, PSOR, coupled multi-regime hysteresis PDE, and Chebyshev
//!   moving-boundary steady-state solver).
//! - [`lsmc`]: Multi-factor mean-reverting commodity simulation (Schwartz 1997
//!   1-factor OU and Schwartz-Smith 2000 2-factor short/long) and parallel
//!   Longstaff-Schwartz (2001) Monte Carlo using `std::thread::scope`.
//! - [`salant`]: Salant (1976) OPEC dominant-firm vs. competitive-fringe dynamic
//!   Cournot-Nash extraction equilibrium (open-loop Nash equilibrium and
//!   discrete-time Markov-Perfect feedback equilibrium).
//! - [`calibration`]: Empirical commodity price calibration (GBM MLE, 1-factor
//!   OU exact Gaussian AR(1) MLE, 2-factor Schwartz-Smith Kalman filter MLE, and
//!   stationary block bootstrap).
//!
//! ## Zero-Dependency Guarantee
//!
//! `hotelling-core` depends strictly on the Rust standard library (`std`). All
//! linear algebra, special functions, PRNG, CSV/JSON serialization, and
//! multi-core parallelism are implemented natively without external crates, and
//! library code forbids `unsafe` as well as `unwrap()`/`expect()`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod calibration;
pub mod error;
pub mod hotelling;
pub mod io;
pub mod linalg;
pub mod lsmc;
pub mod numerics;
pub mod pde;
pub mod pindyck;
pub mod real_options;
pub mod rng;
pub mod salant;

pub use error::{HotellingError, Result};

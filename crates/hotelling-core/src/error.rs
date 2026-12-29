//! Structured error types for `hotelling-core`.
//!
//! Every fallible function in `hotelling-core` returns [`Result<T>`] rather than
//! panicking via `unwrap()` or `expect()`.

use std::fmt;

/// Convenience result alias for `hotelling-core`.
pub type Result<T> = std::result::Result<T, HotellingError>;

/// Comprehensive error enumeration covering validation, linear algebra,
/// numerical convergence, econometric identification, and I/O failures.
#[derive(Debug, Clone, PartialEq)]
pub enum HotellingError {
    /// A model or solver parameter failed domain validation (e.g., non-positive
    /// discount rate, NaN/Inf input, or infeasible cost relationship).
    InvalidParameter {
        /// Parameter name or symbol.
        name: String,
        /// Explanation of why the value is invalid.
        reason: String,
    },
    /// Matrix, vector, or grid dimensions did not match expected sizes.
    InvalidDimension {
        /// Description of expected dimensions.
        expected: String,
        /// Description of observed dimensions.
        actual: String,
    },
    /// A linear system or Jacobian matrix was numerically singular.
    SingularMatrix {
        /// Name of the operation or system where singularity occurred.
        context: String,
        /// Smallest encountered pivot or reciprocal condition proxy.
        pivot: f64,
    },
    /// A covariance or Hessian matrix failed positive-definiteness checks.
    NonPositiveDefinite {
        /// Context describing the matrix (e.g., Cholesky of factor covariance).
        context: String,
    },
    /// An iterative solver failed to meet its tolerance within `max_iter`.
    ConvergenceFailure {
        /// Algorithm identifier (e.g., `"newton_system"`, `"psor"`, `"vfi"`).
        algorithm: String,
        /// Number of iterations executed before aborting.
        iterations: usize,
        /// Final residual norm or error indicator.
        residual: f64,
    },
    /// A mathematical domain error occurred during evaluation (e.g., logarithm
    /// of a non-positive price or root bracket without sign change).
    DomainError {
        /// Description of the violated mathematical precondition.
        message: String,
    },
    /// An empirical AR(1)/OU series exhibited non-stationary persistence
    /// ($\hat{\phi} \ge 1$ or $\hat{\phi} \le 0$), preventing positive mean reversion.
    NonStationaryProcess {
        /// Estimated discrete autoregressive coefficient $\hat{\phi}$.
        phi: f64,
    },
    /// An input price series or dataset was empty.
    EmptySeries {
        /// Series or commodity identifier.
        name: String,
    },
    /// Insufficient sample observations for the requested estimator and degrees
    /// of freedom.
    InsufficientObservations {
        /// Minimum required observations.
        required: usize,
        /// Actual observations available.
        actual: usize,
    },
    /// Underlying filesystem or stream I/O error.
    IoError {
        /// Context path or operation.
        context: String,
        /// Error message captured from `std::io::Error`.
        message: String,
    },
    /// Malformed CSV record, missing column, or invalid numeric literal.
    ParseError {
        /// 1-based line number (0 if unavailable).
        line: usize,
        /// Description of the parsing failure.
        message: String,
    },
    /// Placeholder error returned by scaffolded Stage-1 stubs prior to Stage-2
    /// numerical implementation.
    NotImplemented {
        /// Fully qualified item name.
        item: &'static str,
    },
}

impl HotellingError {
    /// Construct an [`HotellingError::InvalidParameter`] error.
    pub fn invalid_param(name: impl Into<String>, reason: impl Into<String>) -> Self {
        Self::InvalidParameter {
            name: name.into(),
            reason: reason.into(),
        }
    }

    /// Validate that a scalar is finite and strictly positive.
    pub fn check_positive(name: &str, value: f64) -> Result<f64> {
        if !value.is_finite() || value <= 0.0 {
            return Err(Self::invalid_param(
                name,
                format!("must be finite and > 0, got {value}"),
            ));
        }
        Ok(value)
    }

    /// Validate that a scalar is finite and non-negative.
    pub fn check_non_negative(name: &str, value: f64) -> Result<f64> {
        if !value.is_finite() || value < 0.0 {
            return Err(Self::invalid_param(
                name,
                format!("must be finite and >= 0, got {value}"),
            ));
        }
        Ok(value)
    }

    /// Validate that a scalar is finite.
    pub fn check_finite(name: &str, value: f64) -> Result<f64> {
        if !value.is_finite() {
            return Err(Self::invalid_param(
                name,
                format!("must be finite, got {value}"),
            ));
        }
        Ok(value)
    }
}

impl fmt::Display for HotellingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter { name, reason } => {
                write!(f, "invalid parameter `{name}`: {reason}")
            }
            Self::InvalidDimension { expected, actual } => {
                write!(f, "dimension mismatch: expected {expected}, got {actual}")
            }
            Self::SingularMatrix { context, pivot } => {
                write!(f, "singular matrix in {context} (pivot={pivot:.3e})")
            }
            Self::NonPositiveDefinite { context } => {
                write!(f, "matrix is not positive definite in {context}")
            }
            Self::ConvergenceFailure {
                algorithm,
                iterations,
                residual,
            } => write!(
                f,
                "{algorithm} failed to converge after {iterations} iterations (residual={residual:.3e})"
            ),
            Self::DomainError { message } => write!(f, "mathematical domain error: {message}"),
            Self::NonStationaryProcess { phi } => {
                write!(
                    f,
                    "non-stationary process: estimated AR(1) phi={phi:.6} outside (0, 1)"
                )
            }
            Self::EmptySeries { name } => write!(f, "empty series `{name}`"),
            Self::InsufficientObservations { required, actual } => {
                write!(
                    f,
                    "insufficient observations: required at least {required}, got {actual}"
                )
            }
            Self::IoError { context, message } => write!(f, "I/O error ({context}): {message}"),
            Self::ParseError { line, message } => {
                write!(f, "parse error at line {line}: {message}")
            }
            Self::NotImplemented { item } => write!(f, "not yet implemented: {item}"),
        }
    }
}

impl std::error::Error for HotellingError {}

impl From<std::io::Error> for HotellingError {
    fn from(err: std::io::Error) -> Self {
        Self::IoError {
            context: String::from("std::io"),
            message: err.to_string(),
        }
    }
}

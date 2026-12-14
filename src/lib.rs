//! Linear Kalman filtering with a documented subset of FilterPy semantics.
//!
//! This experimental port uses f64, Joseph-form covariance updates and a
//! Cholesky innovation solve. It is not a complete FilterPy replacement.
pub mod kalman;
pub mod noise;

#[cfg(feature = "tracking")]
pub mod tracking;

pub use kalman::{
    rts_smoother, BatchResult, FilterError, Innovation, KalmanFilter, SmootherResult,
    UpdateOutcome, UpdateStatus,
};
pub use noise::{q_continuous_white_noise, q_discrete_white_noise};

#[cfg(feature = "python")]
mod python;

#[cfg(all(feature = "python", feature = "tracking"))]
mod python_tracking;

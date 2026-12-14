//! Linear Kalman filtering with a documented subset of FilterPy semantics.
//!
//! This experimental port uses f64, Joseph-form covariance updates and a
//! Cholesky innovation solve. It is not a complete FilterPy replacement.
pub mod kalman;
pub mod noise;

pub use kalman::{rts_smoother, BatchResult, FilterError, KalmanFilter, SmootherResult};
pub use noise::q_discrete_white_noise;

#[cfg(feature = "python")]
mod python;

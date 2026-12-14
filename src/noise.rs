//! Discrete white-noise process covariance helpers.
//!
//! Adapted from FilterPy's `Q_discrete_white_noise`, copyright 2015 Roger
//! R. Labbe Jr., distributed under the MIT license retained with this project.

use crate::kalman::{ensure_finite_matrix, FilterError};
use nalgebra::DMatrix;

/// Build FilterPy's discrete white-noise covariance for a constant-velocity
/// (`dim=2`), constant-acceleration (`dim=3`), or constant-jerk (`dim=4`) model.
///
/// `dt` and `var` must be finite and nonnegative, and `block_size` positive.
/// With `order_by_dim=true`, coordinates are grouped as `[x, x', y, y']`.
/// Otherwise derivatives are grouped as `[x, y, x', y']`.
///
/// This is the discrete model, not the continuous white-noise covariance.
pub fn q_discrete_white_noise(
    dim: usize,
    dt: f64,
    var: f64,
    block_size: usize,
    order_by_dim: bool,
) -> Result<DMatrix<f64>, FilterError> {
    if !(2..=4).contains(&dim) {
        return Err(FilterError::InvalidParameter("dim must be 2, 3, or 4"));
    }
    if !dt.is_finite() || dt < 0.0 {
        return Err(FilterError::InvalidParameter(
            "dt must be finite and nonnegative",
        ));
    }
    if !var.is_finite() || var < 0.0 {
        return Err(FilterError::InvalidParameter(
            "var must be finite and nonnegative",
        ));
    }
    if block_size == 0 {
        return Err(FilterError::InvalidParameter("block_size must be positive"));
    }
    let n = dim
        .checked_mul(block_size)
        .ok_or(FilterError::InvalidParameter(
            "covariance dimension overflow",
        ))?;
    let length = n
        .checked_mul(n)
        .ok_or(FilterError::InvalidParameter("covariance size overflow"))?;
    let mut data = Vec::new();
    data.try_reserve_exact(length)
        .map_err(|_| FilterError::InvalidParameter("covariance allocation is too large"))?;
    data.resize(length, 0.0);
    let mut q = DMatrix::from_vec(n, n, data);
    if var == 0.0 {
        return Ok(q);
    }

    // Forming G G^T is the same model as FilterPy's explicit polynomials.
    let g: Vec<f64> = match dim {
        2 => vec![0.5 * dt * dt, dt],
        3 => vec![0.5 * dt * dt, dt, 1.0],
        4 => vec![dt * dt * dt / 6.0, 0.5 * dt * dt, dt, 1.0],
        _ => unreachable!("dim was validated"),
    };
    for axis in 0..block_size {
        for row in 0..dim {
            for col in 0..dim {
                let destination_row = if order_by_dim {
                    axis * dim + row
                } else {
                    row * block_size + axis
                };
                let destination_col = if order_by_dim {
                    axis * dim + col
                } else {
                    col * block_size + axis
                };
                q[(destination_row, destination_col)] = g[row] * g[col] * var;
            }
        }
    }
    ensure_finite_matrix("white-noise covariance", &q)?;
    Ok(q)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_velocity_matches_reference() {
        let q = q_discrete_white_noise(2, 0.1, 1.0, 1, true).unwrap();
        let expected = DMatrix::from_row_slice(2, 2, &[0.000025, 0.0005, 0.0005, 0.01]);
        assert!((&q - expected).amax() < 1e-16);
    }

    #[test]
    fn acceleration_and_jerk_match_reference_at_unit_step() {
        let q = q_discrete_white_noise(3, 1.0, 2.0, 1, true).unwrap();
        let expected =
            DMatrix::from_row_slice(3, 3, &[0.5, 1.0, 1.0, 1.0, 2.0, 2.0, 1.0, 2.0, 2.0]);
        assert!((q - expected).amax() < 1e-15);
        let q = q_discrete_white_noise(4, 1.0, 1.0, 1, true).unwrap();
        assert!((q[(0, 0)] - 1.0 / 36.0).abs() < 1e-15);
        assert!((q[(0, 1)] - 1.0 / 12.0).abs() < 1e-15);
        assert!((q[(2, 3)] - 1.0).abs() < 1e-15);
    }

    #[test]
    fn derivative_order_is_a_permutation_of_dimension_order() {
        let grouped = q_discrete_white_noise(3, 0.2, 2.0, 2, true).unwrap();
        let interleaved = q_discrete_white_noise(3, 0.2, 2.0, 2, false).unwrap();
        let permutation = [0, 3, 1, 4, 2, 5];
        for row in 0..6 {
            for col in 0..6 {
                assert_eq!(
                    interleaved[(row, col)],
                    grouped[(permutation[row], permutation[col])]
                );
            }
        }
    }

    #[test]
    fn invalid_noise_parameters_are_rejected() {
        assert!(q_discrete_white_noise(1, 1.0, 1.0, 1, true).is_err());
        assert!(q_discrete_white_noise(2, -0.1, 1.0, 1, true).is_err());
        assert!(q_discrete_white_noise(2, 1.0, -1.0, 1, true).is_err());
        assert!(q_discrete_white_noise(2, 1.0, 1.0, 0, true).is_err());
        assert!(q_discrete_white_noise(2, f64::NAN, 1.0, 1, true).is_err());
        assert!(q_discrete_white_noise(4, f64::MAX, 1.0, 1, true).is_err());
        assert!(q_discrete_white_noise(2, 1.0, 1.0, usize::MAX, true).is_err());
        assert_eq!(
            q_discrete_white_noise(2, f64::MAX, 0.0, 1, true).unwrap(),
            DMatrix::zeros(2, 2)
        );
    }
}

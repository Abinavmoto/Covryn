//! Discrete and discretized continuous white-noise process covariances.
//!
//! Adapted from FilterPy's white-noise helpers, copyright 2015 Roger R. Labbe
//! Jr., distributed under the MIT license retained with this project.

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

/// Discretize continuous white driving noise for a constant-velocity (`dim=2`),
/// constant-acceleration (`dim=3`), or constant-jerk (`dim=4`) model.
///
/// This matches FilterPy 1.4.5's `Q_continuous_white_noise`. `spectral_density`
/// is the continuous driving-noise intensity, not the per-step variance used by
/// `q_discrete_white_noise`. With position units U and time units T, its units
/// are U^2 / T^(2*dim-1); for a constant-velocity model, U^2 / T^3.
/// For `dim=2`, a block is `spectral_density * [[dt^3/3, dt^2/2], [dt^2/2, dt]]`.
///
/// `dt` and `spectral_density` must be finite and nonnegative. A zero interval
/// or zero density gives zero covariance. `block_size` must be positive.
/// `order_by_dim` uses the same coordinate/derivative ordering as the discrete
/// helper; independent coordinate blocks have zero cross-covariance.
pub fn q_continuous_white_noise(
    dim: usize,
    dt: f64,
    spectral_density: f64,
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
    if !spectral_density.is_finite() || spectral_density < 0.0 {
        return Err(FilterError::InvalidParameter(
            "spectral_density must be finite and nonnegative",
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
    if dt == 0.0 || spectral_density == 0.0 {
        return Ok(q);
    }

    // Integrate the outer product of the integrator chain's impulse response.
    // Entry (i,j) is dt^(2d-1-i-j) / ((d-1-i)! (d-1-j)! (2d-1-i-j)).
    const FACTORIAL: [f64; 4] = [1.0, 1.0, 2.0, 6.0];
    for row in 0..dim {
        for col in 0..dim {
            let power = 2 * dim - 1 - row - col;
            let denominator = FACTORIAL[dim - 1 - row] * FACTORIAL[dim - 1 - col] * power as f64;
            let value = dt.powi(power as i32) / denominator * spectral_density;
            for axis in 0..block_size {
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
                q[(destination_row, destination_col)] = value;
            }
        }
    }
    ensure_finite_matrix("continuous white-noise covariance", &q)?;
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

    #[test]
    fn continuous_covariances_match_filterpy_polynomials() {
        let q = q_continuous_white_noise(2, 0.1, 2.0, 1, true).unwrap();
        let expected = DMatrix::from_row_slice(2, 2, &[0.002 / 3.0, 0.01, 0.01, 0.2]);
        assert!((q - expected).amax() < 1e-15);

        let q = q_continuous_white_noise(3, 1.0, 2.0, 1, true).unwrap();
        let expected = DMatrix::from_row_slice(
            3,
            3,
            &[
                0.1,
                0.25,
                1.0 / 3.0,
                0.25,
                2.0 / 3.0,
                1.0,
                1.0 / 3.0,
                1.0,
                2.0,
            ],
        );
        assert!((q - expected).amax() < 1e-15);

        let q = q_continuous_white_noise(4, 1.0, 1.0, 1, true).unwrap();
        let expected = DMatrix::from_row_slice(
            4,
            4,
            &[
                1.0 / 252.0,
                1.0 / 72.0,
                1.0 / 30.0,
                1.0 / 24.0,
                1.0 / 72.0,
                1.0 / 20.0,
                1.0 / 8.0,
                1.0 / 6.0,
                1.0 / 30.0,
                1.0 / 8.0,
                1.0 / 3.0,
                1.0 / 2.0,
                1.0 / 24.0,
                1.0 / 6.0,
                1.0 / 2.0,
                1.0,
            ],
        );
        assert!((q - expected).amax() < 1e-15);
    }

    #[test]
    fn continuous_covariance_composes_across_irregular_intervals() {
        for dim in 2..=4 {
            for (first_dt, second_dt) in [(0.13, 0.27), (0.0, 0.4), (0.4, 0.0)] {
                let first = q_continuous_white_noise(dim, first_dt, 2.3, 1, true).unwrap();
                let second = q_continuous_white_noise(dim, second_dt, 2.3, 1, true).unwrap();
                let combined =
                    q_continuous_white_noise(dim, first_dt + second_dt, 2.3, 1, true).unwrap();
                // Exact transition for the derivative chain x, x', x'', x'''.
                let mut f = DMatrix::identity(dim, dim);
                for row in 0..dim {
                    let mut coefficient = 1.0;
                    for col in row + 1..dim {
                        coefficient *= second_dt / (col - row) as f64;
                        f[(row, col)] = coefficient;
                    }
                }
                let composed = &f * first * f.transpose() + second;
                assert!((composed - combined).amax() < 1e-14, "dim={dim}");
            }
        }
    }

    #[test]
    fn continuous_blocks_preserve_independence_and_derivative_order() {
        for dim in 2..=4 {
            let block = q_continuous_white_noise(dim, 0.25, 0.7, 1, true).unwrap();
            let grouped = q_continuous_white_noise(dim, 0.25, 0.7, 3, true).unwrap();
            let interleaved = q_continuous_white_noise(dim, 0.25, 0.7, 3, false).unwrap();
            for axis in 0..3 {
                for other_axis in 0..3 {
                    for row in 0..dim {
                        for col in 0..dim {
                            let expected = if axis == other_axis {
                                block[(row, col)]
                            } else {
                                0.0
                            };
                            assert_eq!(
                                grouped[(axis * dim + row, other_axis * dim + col)],
                                expected
                            );
                            assert_eq!(
                                interleaved[(row * 3 + axis, col * 3 + other_axis)],
                                expected
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn continuous_noise_rejects_invalid_parameters_and_handles_zero_cases() {
        for dim in [0, 1, 5] {
            assert!(q_continuous_white_noise(dim, 1.0, 1.0, 1, true).is_err());
        }
        for invalid in [-0.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(q_continuous_white_noise(2, invalid, 1.0, 1, true).is_err());
            assert!(q_continuous_white_noise(2, 1.0, invalid, 1, true).is_err());
        }
        assert!(q_continuous_white_noise(2, 1.0, 1.0, 0, true).is_err());
        assert!(q_continuous_white_noise(2, 1.0, 1.0, usize::MAX, true).is_err());
        assert!(q_continuous_white_noise(4, f64::MAX, 1.0, 1, true).is_err());
        assert_eq!(
            q_continuous_white_noise(4, f64::MAX, 0.0, 1, true).unwrap(),
            DMatrix::zeros(4, 4)
        );
        assert_eq!(
            q_continuous_white_noise(4, 0.0, f64::MAX, 1, true).unwrap(),
            DMatrix::zeros(4, 4)
        );
    }
}

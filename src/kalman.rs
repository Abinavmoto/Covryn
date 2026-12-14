//! Linear Kalman filtering and fixed-model Rauch--Tung--Striebel smoothing.
//!
//! The update equations and API concepts are adapted from FilterPy by Roger
//! R. Labbe Jr. (copyright 2015, MIT license). The upstream license is retained
//! in this distribution. This is a deliberately bounded implementation, not a
//! port of every FilterPy filter or every optional argument.

use nalgebra::{DMatrix, DVector, SymmetricEigen};
use std::error::Error;
use std::fmt;

/// An invalid model, invalid input, or a numerical failure.
#[derive(Clone, Debug, PartialEq)]
pub enum FilterError {
    Dimension {
        name: &'static str,
        expected: String,
        actual: String,
    },
    NonFinite(&'static str),
    InvalidParameter(&'static str),
    Covariance {
        name: &'static str,
        reason: &'static str,
    },
    SingularInnovation,
    Numerical(&'static str),
    Batch {
        index: usize,
        source: Box<FilterError>,
    },
    Smoother {
        index: usize,
        source: Box<FilterError>,
    },
}

impl fmt::Display for FilterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dimension { name, expected, actual } => {
                write!(f, "{name} has shape {actual}; expected {expected}")
            }
            Self::NonFinite(name) => write!(f, "{name} must contain only finite values"),
            Self::InvalidParameter(message) => f.write_str(message),
            Self::Covariance { name, reason } => write!(f, "invalid covariance {name}: {reason}"),
            Self::SingularInnovation => f.write_str(
                "innovation covariance S is not positive definite; singular updates are unsupported",
            ),
            Self::Numerical(message) => write!(f, "numerical failure: {message}"),
            Self::Batch { index, source } => write!(f, "batch step {index}: {source}"),
            Self::Smoother { index, source } => write!(f, "smoother step {index}: {source}"),
        }
    }
}

impl Error for FilterError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Batch { source, .. } | Self::Smoother { source, .. } => Some(source.as_ref()),
            _ => None,
        }
    }
}

/// Results use one vector/matrix per time step, in input order.
#[derive(Clone, Debug)]
pub struct BatchResult {
    pub means: Vec<DVector<f64>>,
    pub covariances: Vec<DMatrix<f64>>,
    pub predicted_means: Vec<DVector<f64>>,
    pub predicted_covariances: Vec<DMatrix<f64>>,
}

#[derive(Clone, Debug)]
pub struct SmootherResult {
    pub means: Vec<DVector<f64>>,
    pub covariances: Vec<DMatrix<f64>>,
    pub gains: Vec<DMatrix<f64>>,
    /// Entry k predicts time k+1 from time k. The final entry is the terminal
    /// filtered covariance, matching FilterPy's RTS return convention.
    pub predicted_covariances: Vec<DMatrix<f64>>,
}

/// A fixed linear model with dynamic, nonzero state and measurement dimensions.
///
/// Construction requires finite matrices and symmetric positive-semidefinite
/// P, Q and R. Zero covariances are allowed. Symmetry and eigenvalues are checked
/// to a dimension-scaled floating-point tolerance; accepted roundoff-sized
/// negative eigenvalues are projected to zero. No eigendecomposition runs in
/// the predict/update hot path. An update additionally requires strictly
/// positive-definite S = H P H^T + R; no pseudoinverse or jitter is silently used.
///
/// Every fallible mutation is transactional: errors leave the filter unchanged.
#[derive(Clone, Debug)]
pub struct KalmanFilter {
    x: DVector<f64>,
    p: DMatrix<f64>,
    f: DMatrix<f64>,
    q: DMatrix<f64>,
    h: DMatrix<f64>,
    r: DMatrix<f64>,
    x_prior: DVector<f64>,
    p_prior: DMatrix<f64>,
    x_post: DVector<f64>,
    p_post: DMatrix<f64>,
    y: DVector<f64>,
    s: DMatrix<f64>,
    k: DMatrix<f64>,
    log_likelihood: Option<f64>,
    mahalanobis: Option<f64>,
}

impl KalmanFilter {
    pub fn new(
        x: DVector<f64>,
        p: DMatrix<f64>,
        f: DMatrix<f64>,
        q: DMatrix<f64>,
        h: DMatrix<f64>,
        r: DMatrix<f64>,
    ) -> Result<Self, FilterError> {
        let n = x.len();
        let m = h.nrows();
        if n == 0 || m == 0 {
            return Err(FilterError::InvalidParameter(
                "state and measurement dimensions must both be positive",
            ));
        }
        ensure_finite_vector("x", &x)?;
        matrix_shape("F", &f, n, n)?;
        matrix_shape("H", &h, m, n)?;
        ensure_finite_matrix("F", &f)?;
        ensure_finite_matrix("H", &h)?;
        let p = canonical_covariance("P", p, n)?;
        let q = canonical_covariance("Q", q, n)?;
        let r = canonical_covariance("R", r, m)?;
        Ok(Self {
            x_prior: x.clone(),
            p_prior: p.clone(),
            x_post: x.clone(),
            p_post: p.clone(),
            x,
            p,
            f,
            q,
            h,
            r,
            y: DVector::zeros(m),
            s: DMatrix::zeros(m, m),
            k: DMatrix::zeros(n, m),
            log_likelihood: None,
            mahalanobis: None,
        })
    }

    /// Predict using x = F x + B u and P = alpha^2 F P F^T + Q.
    ///
    /// Supply both control arguments or neither. Fading-memory alpha must be
    /// finite and at least 1. Diagnostics from the last measurement are retained.
    pub fn predict(
        &mut self,
        control: Option<&DVector<f64>>,
        control_model: Option<&DMatrix<f64>>,
        alpha: f64,
    ) -> Result<(), FilterError> {
        let alpha_squared = validate_alpha(alpha)?;
        validate_control(self.dim_x(), control, control_model)?;

        let mut x = &self.f * &self.x;
        if let (Some(u), Some(b)) = (control, control_model) {
            x += b * u;
        }
        let mut p = ((&self.f * &self.p) * self.f.transpose()) * alpha_squared + &self.q;
        symmetrize(&mut p);
        ensure_finite_vector("predicted state", &x)?;
        runtime_covariance("predicted covariance", &p)?;

        self.x_prior = x.clone();
        self.p_prior = p.clone();
        self.x = x;
        self.p = p;
        Ok(())
    }

    /// Incorporate one observation using a Cholesky solve and Joseph covariance
    /// update. `None` skips correction and records the unchanged posterior.
    ///
    /// A missing observation resets y and makes likelihood/Mahalanobis `None`.
    /// As in FilterPy, S and K retain their last measured values in that case.
    pub fn update(&mut self, z: Option<&DVector<f64>>) -> Result<(), FilterError> {
        let Some(z) = z else {
            self.x_post = self.x.clone();
            self.p_post = self.p.clone();
            self.y.fill(0.0);
            self.log_likelihood = None;
            self.mahalanobis = None;
            return Ok(());
        };
        vector_shape("z", z, self.dim_z())?;
        ensure_finite_vector("z", z)?;

        let y = z - &self.h * &self.x;
        let pht = &self.p * self.h.transpose();
        let mut s = &self.h * &pht + &self.r;
        symmetrize(&mut s);
        ensure_finite_vector("innovation", &y)?;
        ensure_finite_matrix("innovation covariance", &s)?;
        let factor = s
            .clone()
            .cholesky()
            .ok_or(FilterError::SingularInnovation)?;
        let k = factor.solve(&pht.transpose()).transpose();
        let x = &self.x + &k * &y;
        let i_kh = DMatrix::identity(self.dim_x(), self.dim_x()) - &k * &self.h;
        let mut p = (&i_kh * &self.p) * i_kh.transpose() + (&k * &self.r) * k.transpose();
        symmetrize(&mut p);

        // Whitening produces a nonnegative quadratic form without forming S^-1
        // or relying on a cancellation-prone y^T S^-1 y dot product.
        let l = factor.l();
        let whitened = l
            .solve_lower_triangular(&y)
            .ok_or(FilterError::SingularInnovation)?;
        let squared_distance = whitened.norm_squared();
        let log_determinant = 2.0 * l.diagonal().iter().map(|value| value.ln()).sum::<f64>();
        let log_likelihood = -0.5
            * (self.dim_z() as f64 * (2.0 * std::f64::consts::PI).ln()
                + log_determinant
                + squared_distance);
        ensure_finite_matrix("Kalman gain", &k)?;
        ensure_finite_vector("posterior state", &x)?;
        runtime_covariance("posterior covariance", &p)?;
        if !squared_distance.is_finite() || !log_likelihood.is_finite() {
            return Err(FilterError::Numerical("innovation diagnostics overflowed"));
        }

        self.x_post = x.clone();
        self.p_post = p.clone();
        self.x = x;
        self.p = p;
        self.y = y;
        self.s = s;
        self.k = k;
        self.log_likelihood = Some(log_likelihood);
        self.mahalanobis = Some(squared_distance.sqrt());
        Ok(())
    }

    /// Run a complete sequence within Rust. Errors include the zero-based step
    /// index and leave `self` as it was before the batch.
    ///
    /// `update_first = false` performs predict then update. If true, posterior
    /// outputs precede each prediction and the final live state is a prediction,
    /// following FilterPy's batch convention. Models remain fixed through a batch.
    pub fn batch_filter(
        &mut self,
        measurements: &[Option<DVector<f64>>],
        alpha: f64,
        update_first: bool,
        control_model: Option<&DMatrix<f64>>,
        controls: Option<&[DVector<f64>]>,
    ) -> Result<BatchResult, FilterError> {
        validate_alpha(alpha)?;
        if controls.is_some() != control_model.is_some() {
            return Err(FilterError::InvalidParameter(
                "batch control_model and controls must be supplied together",
            ));
        }
        if let Some(controls) = controls {
            if controls.len() != measurements.len() {
                return Err(FilterError::InvalidParameter(
                    "controls and measurements must have the same number of steps",
                ));
            }
            if let Some(b) = control_model {
                if b.nrows() != self.dim_x() || b.ncols() == 0 {
                    return Err(FilterError::Dimension {
                        name: "B",
                        expected: format!("({}, positive control dimension)", self.dim_x()),
                        actual: format!("({}, {})", b.nrows(), b.ncols()),
                    });
                }
                ensure_finite_matrix("B", b)?;
            }
        }
        let mut working = self.clone();
        let mut result = BatchResult {
            means: Vec::with_capacity(measurements.len()),
            covariances: Vec::with_capacity(measurements.len()),
            predicted_means: Vec::with_capacity(measurements.len()),
            predicted_covariances: Vec::with_capacity(measurements.len()),
        };
        for (index, measurement) in measurements.iter().enumerate() {
            let control = controls.map(|values| &values[index]);
            let step = (|| {
                if update_first {
                    working.update(measurement.as_ref())?;
                    result.means.push(working.x.clone());
                    result.covariances.push(working.p.clone());
                    working.predict(control, control_model, alpha)?;
                    result.predicted_means.push(working.x.clone());
                    result.predicted_covariances.push(working.p.clone());
                } else {
                    working.predict(control, control_model, alpha)?;
                    result.predicted_means.push(working.x.clone());
                    result.predicted_covariances.push(working.p.clone());
                    working.update(measurement.as_ref())?;
                    result.means.push(working.x.clone());
                    result.covariances.push(working.p.clone());
                }
                Ok::<(), FilterError>(())
            })();
            step.map_err(|source| FilterError::Batch {
                index,
                source: Box::new(source),
            })?;
        }
        *self = working;
        Ok(result)
    }

    pub fn dim_x(&self) -> usize {
        self.x.len()
    }
    pub fn dim_z(&self) -> usize {
        self.h.nrows()
    }
    pub fn x(&self) -> &DVector<f64> {
        &self.x
    }
    pub fn p(&self) -> &DMatrix<f64> {
        &self.p
    }
    pub fn f(&self) -> &DMatrix<f64> {
        &self.f
    }
    pub fn q(&self) -> &DMatrix<f64> {
        &self.q
    }
    pub fn h(&self) -> &DMatrix<f64> {
        &self.h
    }
    pub fn r(&self) -> &DMatrix<f64> {
        &self.r
    }
    pub fn x_prior(&self) -> &DVector<f64> {
        &self.x_prior
    }
    pub fn p_prior(&self) -> &DMatrix<f64> {
        &self.p_prior
    }
    pub fn x_post(&self) -> &DVector<f64> {
        &self.x_post
    }
    pub fn p_post(&self) -> &DMatrix<f64> {
        &self.p_post
    }
    pub fn y(&self) -> &DVector<f64> {
        &self.y
    }
    pub fn s(&self) -> &DMatrix<f64> {
        &self.s
    }
    pub fn k(&self) -> &DMatrix<f64> {
        &self.k
    }
    pub fn log_likelihood(&self) -> Option<f64> {
        self.log_likelihood
    }
    pub fn mahalanobis(&self) -> Option<f64> {
        self.mahalanobis
    }
}

/// Fixed-model RTS smoother, matching FilterPy's alpha=1, uncontrolled equations.
///
/// Inputs must be chronological filtered posteriors from that model. This
/// function has no fading-memory, control-input, or time-varying-model support.
/// Each predicted covariance must be positive definite. Empty input is allowed.
pub fn rts_smoother(
    xs: &[DVector<f64>],
    ps: &[DMatrix<f64>],
    f: &DMatrix<f64>,
    q: &DMatrix<f64>,
) -> Result<SmootherResult, FilterError> {
    if xs.len() != ps.len() {
        return Err(FilterError::InvalidParameter(
            "xs and ps must have the same number of steps",
        ));
    }
    let n = f.nrows();
    if n == 0 {
        return Err(FilterError::InvalidParameter(
            "state dimension must be positive",
        ));
    }
    matrix_shape("F", f, n, n)?;
    ensure_finite_matrix("F", f)?;
    let q = canonical_covariance("Q", q.clone(), n)?;
    let mut covariances = Vec::with_capacity(ps.len());
    for (index, (x, p)) in xs.iter().zip(ps).enumerate() {
        let check = (|| {
            vector_shape("filtered state", x, n)?;
            ensure_finite_vector("filtered state", x)?;
            canonical_covariance("filtered covariance", p.clone(), n)
        })();
        covariances.push(check.map_err(|source| FilterError::Smoother {
            index,
            source: Box::new(source),
        })?);
    }
    let mut result = SmootherResult {
        means: xs.to_vec(),
        predicted_covariances: covariances.clone(),
        covariances,
        gains: vec![DMatrix::zeros(n, n); xs.len()],
    };
    for index in (0..xs.len().saturating_sub(1)).rev() {
        let step = (|| {
            // Index `index` has not yet been smoothed by this backward pass.
            let current_p = &result.covariances[index];
            let cross = current_p * f.transpose();
            let mut predicted_p = f * &cross + &q;
            symmetrize(&mut predicted_p);
            runtime_covariance("RTS predicted covariance", &predicted_p)?;
            let factor = predicted_p.clone().cholesky().ok_or(FilterError::Numerical(
                "RTS predicted covariance is not positive definite; pseudoinverse smoothing is unsupported",
            ))?;
            let gain = factor.solve(&cross.transpose()).transpose();
            let mean = &result.means[index]
                + &gain * (&result.means[index + 1] - f * &result.means[index]);
            let covariance = current_p
                + (&gain * (&result.covariances[index + 1] - &predicted_p)) * gain.transpose();
            ensure_finite_matrix("RTS gain", &gain)?;
            ensure_finite_vector("RTS state", &mean)?;
            // Unlike filtering, callers can supply mutually inconsistent
            // posterior covariances; check the complete smoother result here.
            let covariance = canonical_covariance("smoothed covariance", covariance, n)?;
            Ok::<_, FilterError>((mean, covariance, gain, predicted_p))
        })();
        let (mean, covariance, gain, predicted_p) =
            step.map_err(|source| FilterError::Smoother {
                index,
                source: Box::new(source),
            })?;
        result.means[index] = mean;
        result.covariances[index] = covariance;
        result.gains[index] = gain;
        result.predicted_covariances[index] = predicted_p;
    }
    Ok(result)
}

fn validate_alpha(alpha: f64) -> Result<f64, FilterError> {
    if !alpha.is_finite() || alpha < 1.0 || !(alpha * alpha).is_finite() {
        return Err(FilterError::InvalidParameter(
            "alpha must be finite, at least 1, and have a finite square",
        ));
    }
    Ok(alpha * alpha)
}

fn validate_control(
    n: usize,
    u: Option<&DVector<f64>>,
    b: Option<&DMatrix<f64>>,
) -> Result<(), FilterError> {
    match (u, b) {
        (None, None) => Ok(()),
        (Some(u), Some(b)) => {
            if u.is_empty() {
                return Err(FilterError::InvalidParameter(
                    "control dimension must be positive",
                ));
            }
            matrix_shape("B", b, n, u.len())?;
            ensure_finite_vector("u", u)?;
            ensure_finite_matrix("B", b)
        }
        _ => Err(FilterError::InvalidParameter(
            "control and control_model must be supplied together",
        )),
    }
}

fn vector_shape(name: &'static str, x: &DVector<f64>, length: usize) -> Result<(), FilterError> {
    if x.len() != length {
        return Err(FilterError::Dimension {
            name,
            expected: format!("({length},)"),
            actual: format!("({},)", x.len()),
        });
    }
    Ok(())
}

fn matrix_shape(
    name: &'static str,
    a: &DMatrix<f64>,
    rows: usize,
    cols: usize,
) -> Result<(), FilterError> {
    if a.nrows() != rows || a.ncols() != cols {
        return Err(FilterError::Dimension {
            name,
            expected: format!("({rows}, {cols})"),
            actual: format!("({}, {})", a.nrows(), a.ncols()),
        });
    }
    Ok(())
}

fn ensure_finite_vector(name: &'static str, x: &DVector<f64>) -> Result<(), FilterError> {
    if x.iter().any(|value| !value.is_finite()) {
        return Err(FilterError::NonFinite(name));
    }
    Ok(())
}

pub(crate) fn ensure_finite_matrix(
    name: &'static str,
    a: &DMatrix<f64>,
) -> Result<(), FilterError> {
    if a.iter().any(|value| !value.is_finite()) {
        return Err(FilterError::NonFinite(name));
    }
    Ok(())
}

fn max_abs(a: &DMatrix<f64>) -> f64 {
    a.iter()
        .fold(0.0_f64, |current, value| current.max(value.abs()))
}

fn symmetrize(a: &mut DMatrix<f64>) {
    for row in 0..a.nrows() {
        for col in 0..row {
            if a[(row, col)] != a[(col, row)] {
                let average = a[(row, col)] * 0.5 + a[(col, row)] * 0.5;
                a[(row, col)] = average;
                a[(col, row)] = average;
            }
        }
    }
}

fn runtime_covariance(name: &'static str, a: &DMatrix<f64>) -> Result<(), FilterError> {
    ensure_finite_matrix(name, a)?;
    let tolerance = (128.0 * f64::EPSILON * a.nrows() as f64) * max_abs(a);
    if (0..a.nrows()).any(|index| a[(index, index)] < -tolerance) {
        return Err(FilterError::Covariance {
            name,
            reason: "computed a negative variance",
        });
    }
    Ok(())
}

fn canonical_covariance(
    name: &'static str,
    mut a: DMatrix<f64>,
    dimension: usize,
) -> Result<DMatrix<f64>, FilterError> {
    matrix_shape(name, &a, dimension, dimension)?;
    ensure_finite_matrix(name, &a)?;
    let scale = max_abs(&a);
    if scale == 0.0 {
        return Ok(a);
    }
    let tolerance = 128.0 * f64::EPSILON * dimension as f64;
    // Normalize before subtraction/eigendecomposition to avoid overflow when
    // a finite covariance has a large magnitude.
    for row in 0..dimension {
        for col in 0..row {
            if (a[(row, col)] / scale - a[(col, row)] / scale).abs() > tolerance {
                return Err(FilterError::Covariance {
                    name,
                    reason: "must be symmetric",
                });
            }
        }
    }
    symmetrize(&mut a);
    let max_iterations = dimension
        .saturating_mul(dimension)
        .saturating_mul(100)
        .max(100);
    let eigen = SymmetricEigen::try_new(&a / scale, f64::EPSILON, max_iterations).ok_or(
        FilterError::Covariance {
            name,
            reason: "eigenvalue validation did not converge",
        },
    )?;
    if eigen.eigenvalues.iter().any(|value| !value.is_finite()) {
        return Err(FilterError::Covariance {
            name,
            reason: "eigenvalue validation was not finite",
        });
    }
    if eigen.eigenvalues.iter().any(|value| *value < -tolerance) {
        return Err(FilterError::Covariance {
            name,
            reason: "must be positive semidefinite",
        });
    }
    if eigen.eigenvalues.iter().any(|value| *value < 0.0) {
        let values = eigen.eigenvalues.map(|value| value.max(0.0));
        a = (&eigen.eigenvectors * DMatrix::from_diagonal(&values))
            * eigen.eigenvectors.transpose()
            * scale;
        symmetrize(&mut a);
        ensure_finite_matrix(name, &a)?;
    }
    Ok(a)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar_filter(p: f64, q: f64, r: f64) -> KalmanFilter {
        KalmanFilter::new(
            DVector::from_vec(vec![0.0]),
            DMatrix::from_element(1, 1, p),
            DMatrix::identity(1, 1),
            DMatrix::from_element(1, 1, q),
            DMatrix::identity(1, 1),
            DMatrix::from_element(1, 1, r),
        )
        .unwrap()
    }

    #[test]
    fn scalar_update_matches_closed_form_and_diagnostics() {
        let mut filter = scalar_filter(1.0, 0.0, 1.0);
        filter.predict(None, None, 1.0).unwrap();
        filter.update(Some(&DVector::from_vec(vec![2.0]))).unwrap();
        assert!((filter.x()[0] - 1.0).abs() < 1e-14);
        assert!((filter.p()[(0, 0)] - 0.5).abs() < 1e-14);
        assert!((filter.k()[(0, 0)] - 0.5).abs() < 1e-14);
        assert!((filter.mahalanobis().unwrap() - 2.0_f64.sqrt()).abs() < 1e-14);
        let expected = -0.5 * ((4.0 * std::f64::consts::PI).ln() + 2.0);
        assert!((filter.log_likelihood().unwrap() - expected).abs() < 1e-14);
        assert_eq!(filter.x_prior()[0], 0.0);
        assert_eq!(filter.x_post(), filter.x());
    }

    #[test]
    fn singular_update_is_atomic_and_zero_covariances_are_valid() {
        let mut filter = scalar_filter(0.0, 0.0, 0.0);
        let before = filter.clone();
        assert_eq!(
            filter.update(Some(&DVector::from_vec(vec![1.0]))),
            Err(FilterError::SingularInnovation)
        );
        assert_eq!(filter.x(), before.x());
        assert_eq!(filter.p(), before.p());
        assert_eq!(filter.y(), before.y());
        assert_eq!(filter.log_likelihood(), None);
    }

    #[test]
    fn rejects_indefinite_and_nonsymmetric_models() {
        let make = |p| {
            KalmanFilter::new(
                DVector::zeros(2),
                p,
                DMatrix::identity(2, 2),
                DMatrix::zeros(2, 2),
                DMatrix::identity(2, 2),
                DMatrix::identity(2, 2),
            )
        };
        assert!(make(DMatrix::from_row_slice(2, 2, &[1.0, 2.0, 2.0, 1.0])).is_err());
        assert!(make(DMatrix::from_row_slice(2, 2, &[1.0, 0.1, 0.0, 1.0])).is_err());
        assert!(make(DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, -1e-3])).is_err());
        assert!(make(DMatrix::from_element(2, 2, f64::NAN)).is_err());
        assert!(make(DMatrix::zeros(1, 1)).is_err());
    }

    #[test]
    fn invalid_predict_and_observation_preserve_state() {
        let mut filter = scalar_filter(1.0, 0.0, 1.0);
        assert!(filter.predict(None, None, 0.99).is_err());
        assert!(filter.predict(None, None, f64::NAN).is_err());
        assert!(filter
            .predict(Some(&DVector::from_vec(vec![1.0])), None, 1.0)
            .is_err());
        assert!(filter
            .update(Some(&DVector::from_vec(vec![f64::INFINITY])))
            .is_err());
        assert_eq!(filter.x()[0], 0.0);
        assert_eq!(filter.p()[(0, 0)], 1.0);
    }

    #[test]
    fn a_failed_batch_does_not_commit_earlier_steps() {
        let mut filter = scalar_filter(1.0, 0.1, 1.0);
        let zs = vec![
            Some(DVector::from_vec(vec![1.0])),
            Some(DVector::from_vec(vec![1.0, 2.0])),
        ];
        let error = filter
            .batch_filter(&zs, 1.0, false, None, None)
            .unwrap_err();
        assert!(matches!(error, FilterError::Batch { index: 1, .. }));
        assert_eq!(filter.x()[0], 0.0);
        assert_eq!(filter.p()[(0, 0)], 1.0);
        assert_eq!(filter.log_likelihood(), None);
    }

    #[test]
    fn missing_observations_and_controls_follow_both_batch_orders() {
        let mut filter = scalar_filter(1.0, 0.0, 1.0);
        let zs = vec![None, Some(DVector::from_vec(vec![4.0]))];
        let controls = vec![DVector::from_vec(vec![2.0]); 2];
        let b = DMatrix::identity(1, 1);
        let batch = filter
            .batch_filter(&zs, 1.0, false, Some(&b), Some(&controls))
            .unwrap();
        assert_eq!(batch.means[0][0], 2.0);
        assert_eq!(batch.means[1][0], 4.0);
        let mut filter = scalar_filter(1.0, 0.0, 1.0);
        let batch = filter
            .batch_filter(&zs, 1.0, true, Some(&b), Some(&controls))
            .unwrap();
        assert_eq!(batch.means[0][0], 0.0);
        assert!((batch.means[1][0] - 3.0).abs() < 1e-14);
        assert!((filter.x()[0] - 5.0).abs() < 1e-14);
        filter.update(None).unwrap();
        assert_eq!(filter.log_likelihood(), None);
        assert_eq!(filter.y()[0], 0.0);
        assert_eq!(filter.x_post(), filter.x());
    }

    #[test]
    fn scalar_rts_matches_closed_form() {
        let xs = vec![DVector::from_vec(vec![0.0]), DVector::from_vec(vec![1.0])];
        let ps = vec![DMatrix::identity(1, 1); 2];
        let result =
            rts_smoother(&xs, &ps, &DMatrix::identity(1, 1), &DMatrix::identity(1, 1)).unwrap();
        assert!((result.means[0][0] - 0.5).abs() < 1e-14);
        assert!((result.covariances[0][(0, 0)] - 0.75).abs() < 1e-14);
        assert!((result.gains[0][(0, 0)] - 0.5).abs() < 1e-14);
        assert_eq!(result.means[1][0], 1.0);
        assert_eq!(result.gains[1][(0, 0)], 0.0);
    }
}

//! Linear Kalman filtering and fixed-model Rauch--Tung--Striebel smoothing.
//!
//! The update equations and API concepts are adapted from FilterPy by Roger
//! R. Labbe Jr. (copyright 2015, MIT license). The upstream license is retained
//! in this distribution. This is a deliberately bounded implementation, not a
//! port of every FilterPy filter or every optional argument.

use nalgebra::{
    linalg::Cholesky, Const, DMatrix, DVector, Dim, Dyn, Matrix, SMatrix, SVector, Storage,
    StorageMut, SymmetricEigen, U1,
};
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

/// Diagnostics for a candidate observation evaluated against the current state.
///
/// `mahalanobis_squared` is the normalized innovation squared (NIS), not its
/// square root. These diagnostics do not imply that the observation was used.
#[derive(Clone, Debug, PartialEq)]
pub struct Innovation {
    pub residual: DVector<f64>,
    pub covariance: DMatrix<f64>,
    pub mahalanobis_squared: f64,
    pub log_likelihood: f64,
}

/// Whether a correction incorporated, rejected, or lacked an observation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpdateStatus {
    Accepted,
    Rejected,
    Missing,
}

/// A gated correction result. Rejected observations retain their diagnostic
/// evidence here while the live filter remains unchanged.
#[derive(Clone, Debug, PartialEq)]
pub struct UpdateOutcome {
    pub status: UpdateStatus,
    pub innovation: Option<Innovation>,
}

struct PreparedInnovation {
    innovation: Innovation,
    cross_covariance: DMatrix<f64>,
    factor: Cholesky<f64, Dyn>,
}

// These stack-backed temporaries cover the dimensions used by the streaming
// and tracking APIs. Public state remains owned dynamic matrices, so model
// setters, references and copied snapshots keep their existing contracts.
struct SmallInnovation<const N: usize, const M: usize> {
    residual: SVector<f64, M>,
    covariance: SMatrix<f64, M, M>,
    cross_covariance: SMatrix<f64, N, M>,
    factor: Cholesky<f64, Const<M>>,
    mahalanobis_squared: f64,
    log_likelihood: f64,
}

impl<const N: usize, const M: usize> SmallInnovation<N, M> {
    fn into_innovation(self) -> Innovation {
        Innovation {
            residual: DVector::from_column_slice(self.residual.as_slice()),
            covariance: DMatrix::from_column_slice(M, M, self.covariance.as_slice()),
            mahalanobis_squared: self.mahalanobis_squared,
            log_likelihood: self.log_likelihood,
        }
    }
}

struct CorrectionResult {
    status: UpdateStatus,
    mahalanobis_squared: Option<f64>,
    innovation: Option<Innovation>,
}

/// A linear filter with fixed, nonzero state and measurement dimensions.
///
/// Construction requires finite matrices and symmetric positive-semidefinite
/// P, Q and R. Zero covariances are allowed. Symmetry and eigenvalues are checked
/// to a dimension-scaled floating-point tolerance; accepted roundoff-sized
/// negative eigenvalues are projected to zero. Model setters and reset validate
/// their new covariances; ordinary predict/update calls do not eigendecompose
/// them. An update additionally requires strictly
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

    /// Replace F and Q together without changing dimensions or filter state.
    ///
    /// Both matrices are validated before either is committed. Existing prior,
    /// posterior and innovation diagnostics retain their historical values.
    pub fn set_process_model(
        &mut self,
        f: DMatrix<f64>,
        q: DMatrix<f64>,
    ) -> Result<(), FilterError> {
        let n = self.dim_x();
        matrix_shape("F", &f, n, n)?;
        ensure_finite_matrix("F", &f)?;
        let q = canonical_covariance("Q", q, n)?;
        self.f = f;
        self.q = q;
        Ok(())
    }

    /// Replace H and R together, retaining state and measurement dimensions.
    ///
    /// Existing diagnostics still describe the last incorporated observation;
    /// use `innovation` to assess a candidate with the new model.
    pub fn set_measurement_model(
        &mut self,
        h: DMatrix<f64>,
        r: DMatrix<f64>,
    ) -> Result<(), FilterError> {
        matrix_shape("H", &h, self.dim_z(), self.dim_x())?;
        ensure_finite_matrix("H", &h)?;
        let r = canonical_covariance("R", r, self.dim_z())?;
        self.h = h;
        self.r = r;
        Ok(())
    }

    /// Reset state and covariance while retaining F, Q, H and R.
    ///
    /// Prior and posterior snapshots become the new state. Residual, innovation
    /// covariance and gain become zero; likelihood and Mahalanobis are cleared.
    /// Invalid inputs leave the entire filter unchanged.
    pub fn reset(&mut self, x: DVector<f64>, p: DMatrix<f64>) -> Result<(), FilterError> {
        vector_shape("x", &x, self.dim_x())?;
        ensure_finite_vector("x", &x)?;
        let p = canonical_covariance("P", p, self.dim_x())?;

        self.x_prior.copy_from(&x);
        self.p_prior.copy_from(&p);
        self.x_post.copy_from(&x);
        self.p_post.copy_from(&p);
        self.x = x;
        self.p = p;
        self.y.fill(0.0);
        self.s.fill(0.0);
        self.k.fill(0.0);
        self.log_likelihood = None;
        self.mahalanobis = None;
        Ok(())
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

        match self.dim_x() {
            1 => self.predict_small::<1>(control, control_model, alpha_squared),
            2 => self.predict_small::<2>(control, control_model, alpha_squared),
            4 => self.predict_small::<4>(control, control_model, alpha_squared),
            6 => self.predict_small::<6>(control, control_model, alpha_squared),
            _ => self.predict_dynamic(control, control_model, alpha_squared),
        }
    }

    // Keep the general-dimension implementation separate from the unrolled
    // small-matrix dispatch, so it does not share their large inlined body.
    #[inline(never)]
    fn predict_dynamic(
        &mut self,
        control: Option<&DVector<f64>>,
        control_model: Option<&DMatrix<f64>>,
        alpha_squared: f64,
    ) -> Result<(), FilterError> {
        let mut x = &self.f * &self.x;
        if let (Some(u), Some(b)) = (control, control_model) {
            x += b * u;
        }
        let mut p = ((&self.f * &self.p) * self.f.transpose()) * alpha_squared + &self.q;
        symmetrize(&mut p);
        ensure_finite_vector("predicted state", &x)?;
        runtime_covariance("predicted covariance", &p)?;

        self.x_prior.copy_from(&x);
        self.p_prior.copy_from(&p);
        self.x = x;
        self.p = p;
        Ok(())
    }

    fn predict_small<const N: usize>(
        &mut self,
        control: Option<&DVector<f64>>,
        control_model: Option<&DMatrix<f64>>,
        alpha_squared: f64,
    ) -> Result<(), FilterError> {
        let f = SMatrix::<f64, N, N>::from_column_slice(self.f.as_slice());
        let p = SMatrix::<f64, N, N>::from_column_slice(self.p.as_slice());
        let q = SMatrix::<f64, N, N>::from_column_slice(self.q.as_slice());
        let mut x = f * SVector::<f64, N>::from_column_slice(self.x.as_slice());
        if let (Some(u), Some(b)) = (control, control_model) {
            // Arbitrarily sized controls retain the existing dynamic product.
            let delta = b * u;
            x += SVector::<f64, N>::from_column_slice(delta.as_slice());
        }
        let mut predicted_p = (f * p * f.transpose()) * alpha_squared + q;
        symmetrize(&mut predicted_p);
        ensure_finite_vector("predicted state", &x)?;
        runtime_covariance("predicted covariance", &predicted_p)?;

        // Only commit after all fallible work. Existing buffers never alias
        // the stack temporaries or a caller's input.
        self.x_prior.copy_from(&x);
        self.p_prior.copy_from(&predicted_p);
        self.x.copy_from(&x);
        self.p.copy_from(&predicted_p);
        Ok(())
    }

    /// Incorporate one observation using a Cholesky solve and Joseph covariance
    /// update. `None` skips correction and records the unchanged posterior.
    ///
    /// A missing observation resets y and makes likelihood/Mahalanobis `None`.
    /// As in FilterPy, S and K retain their last measured values in that case.
    pub fn update(&mut self, z: Option<&DVector<f64>>) -> Result<(), FilterError> {
        self.correct(z, None, false).map(|_| ())
    }

    /// Assess an observation without changing state or stored diagnostics.
    ///
    /// This uses the current x/P and H/R. Call after prediction when assessing
    /// an observation for the next time step. S must be positive definite.
    pub fn innovation(&self, z: &DVector<f64>) -> Result<Innovation, FilterError> {
        match (self.dim_x(), self.dim_z()) {
            (1, 1) => Ok(self.prepare_small_innovation::<1, 1>(z)?.into_innovation()),
            (2, 1) => Ok(self.prepare_small_innovation::<2, 1>(z)?.into_innovation()),
            (4, 2) => Ok(self.prepare_small_innovation::<4, 2>(z)?.into_innovation()),
            (6, 3) => Ok(self.prepare_small_innovation::<6, 3>(z)?.into_innovation()),
            (6, 4) => Ok(self.prepare_small_innovation::<6, 4>(z)?.into_innovation()),
            _ => Ok(self.prepare_innovation(z)?.innovation),
        }
    }

    /// Return candidate (NIS, log-likelihood) without allocating owned residual
    /// and covariance outputs on the specialized small-dimensional paths.
    /// This has the same validation and nonmutation contract as `innovation`.
    pub fn innovation_summary(&self, z: &DVector<f64>) -> Result<(f64, f64), FilterError> {
        fn summary<const N: usize, const M: usize>(value: SmallInnovation<N, M>) -> (f64, f64) {
            (value.mahalanobis_squared, value.log_likelihood)
        }
        Ok(match (self.dim_x(), self.dim_z()) {
            (1, 1) => summary(self.prepare_small_innovation::<1, 1>(z)?),
            (2, 1) => summary(self.prepare_small_innovation::<2, 1>(z)?),
            (4, 2) => summary(self.prepare_small_innovation::<4, 2>(z)?),
            (6, 3) => summary(self.prepare_small_innovation::<6, 3>(z)?),
            (6, 4) => summary(self.prepare_small_innovation::<6, 4>(z)?),
            _ => {
                let value = self.prepare_innovation(z)?.innovation;
                (value.mahalanobis_squared, value.log_likelihood)
            }
        })
    }

    /// Correct only when the normalized innovation squared passes an optional
    /// gate. `None` disables gating; a threshold must be finite and nonnegative.
    ///
    /// A distance strictly greater than the threshold is rejected. Rejection
    /// leaves every filter field unchanged, including historical diagnostics;
    /// candidate diagnostics are returned in the outcome. Equality is accepted.
    /// A missing observation follows `update(None)` and has no innovation.
    pub fn update_gated(
        &mut self,
        z: Option<&DVector<f64>>,
        max_mahalanobis_squared: Option<f64>,
    ) -> Result<UpdateOutcome, FilterError> {
        let result = self.correct(z, max_mahalanobis_squared, true)?;
        Ok(UpdateOutcome {
            status: result.status,
            innovation: result.innovation,
        })
    }

    /// Correct with the same gate, diagnostics and atomicity as `update_gated`,
    /// returning only (status, NIS). Missing observations have no NIS. The full
    /// accepted-update diagnostics remain available through the usual getters.
    pub fn update_gated_summary(
        &mut self,
        z: Option<&DVector<f64>>,
        max_mahalanobis_squared: Option<f64>,
    ) -> Result<(UpdateStatus, Option<f64>), FilterError> {
        let result = self.correct(z, max_mahalanobis_squared, false)?;
        Ok((result.status, result.mahalanobis_squared))
    }

    fn correct(
        &mut self,
        z: Option<&DVector<f64>>,
        max_mahalanobis_squared: Option<f64>,
        return_innovation: bool,
    ) -> Result<CorrectionResult, FilterError> {
        if let Some(limit) = max_mahalanobis_squared {
            if !limit.is_finite() || limit < 0.0 {
                return Err(FilterError::InvalidParameter(
                    "max_mahalanobis_squared must be finite and nonnegative",
                ));
            }
        }
        let Some(z) = z else {
            self.record_missing_observation();
            return Ok(CorrectionResult {
                status: UpdateStatus::Missing,
                mahalanobis_squared: None,
                innovation: None,
            });
        };
        match (self.dim_x(), self.dim_z()) {
            (1, 1) => self.correct_small::<1, 1>(z, max_mahalanobis_squared, return_innovation),
            (2, 1) => self.correct_small::<2, 1>(z, max_mahalanobis_squared, return_innovation),
            (4, 2) => self.correct_small::<4, 2>(z, max_mahalanobis_squared, return_innovation),
            (6, 3) => self.correct_small::<6, 3>(z, max_mahalanobis_squared, return_innovation),
            (6, 4) => self.correct_small::<6, 4>(z, max_mahalanobis_squared, return_innovation),
            _ => self.correct_dynamic(z, max_mahalanobis_squared, return_innovation),
        }
    }

    #[inline(never)]
    fn correct_dynamic(
        &mut self,
        z: &DVector<f64>,
        max_mahalanobis_squared: Option<f64>,
        return_innovation: bool,
    ) -> Result<CorrectionResult, FilterError> {
        let prepared = self.prepare_innovation(z)?;
        let nis = prepared.innovation.mahalanobis_squared;
        let rejected = max_mahalanobis_squared.is_some_and(|limit| nis > limit);
        if !rejected {
            self.apply_prepared_update(&prepared)?;
        }
        Ok(CorrectionResult {
            status: if rejected {
                UpdateStatus::Rejected
            } else {
                UpdateStatus::Accepted
            },
            mahalanobis_squared: Some(nis),
            innovation: return_innovation.then_some(prepared.innovation),
        })
    }

    fn record_missing_observation(&mut self) {
        self.x_post.copy_from(&self.x);
        self.p_post.copy_from(&self.p);
        self.y.fill(0.0);
        self.log_likelihood = None;
        self.mahalanobis = None;
    }

    fn prepare_innovation(&self, z: &DVector<f64>) -> Result<PreparedInnovation, FilterError> {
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

        // Whitening produces a nonnegative quadratic form without forming S^-1
        // or relying on a cancellation-prone y^T S^-1 y dot product.
        // Triangular solving and diagonal access never read the dirty upper
        // triangle. Borrow the factor instead of allocating a zeroed copy.
        let l = factor.l_dirty();
        let whitened = l
            .solve_lower_triangular(&y)
            .ok_or(FilterError::SingularInnovation)?;
        let squared_distance = whitened.norm_squared();
        let log_determinant = 2.0 * l.diagonal().iter().map(|value| value.ln()).sum::<f64>();
        let log_likelihood = -0.5
            * (self.dim_z() as f64 * (2.0 * std::f64::consts::PI).ln()
                + log_determinant
                + squared_distance);
        if !squared_distance.is_finite() || !log_likelihood.is_finite() {
            return Err(FilterError::Numerical("innovation diagnostics overflowed"));
        }
        Ok(PreparedInnovation {
            innovation: Innovation {
                residual: y,
                covariance: s,
                mahalanobis_squared: squared_distance,
                log_likelihood,
            },
            cross_covariance: pht,
            factor,
        })
    }

    fn apply_prepared_update(&mut self, prepared: &PreparedInnovation) -> Result<(), FilterError> {
        let PreparedInnovation {
            innovation,
            cross_covariance,
            factor,
        } = prepared;
        let mut gain_transpose = cross_covariance.transpose();
        factor.solve_mut(&mut gain_transpose);
        let k = gain_transpose.transpose();
        let x = &self.x + &k * &innovation.residual;
        let i_kh = DMatrix::identity(self.dim_x(), self.dim_x()) - &k * &self.h;
        let mut p = (&i_kh * &self.p) * i_kh.transpose() + (&k * &self.r) * k.transpose();
        symmetrize(&mut p);
        ensure_finite_matrix("Kalman gain", &k)?;
        ensure_finite_vector("posterior state", &x)?;
        runtime_covariance("posterior covariance", &p)?;

        self.x_post.copy_from(&x);
        self.p_post.copy_from(&p);
        self.x = x;
        self.p = p;
        self.y.copy_from(&innovation.residual);
        self.s.copy_from(&innovation.covariance);
        self.k.copy_from(&k);
        self.log_likelihood = Some(innovation.log_likelihood);
        self.mahalanobis = Some(innovation.mahalanobis_squared.sqrt());
        Ok(())
    }

    fn prepare_small_innovation<const N: usize, const M: usize>(
        &self,
        z: &DVector<f64>,
    ) -> Result<SmallInnovation<N, M>, FilterError> {
        vector_shape("z", z, self.dim_z())?;
        ensure_finite_vector("z", z)?;
        let h = SMatrix::<f64, M, N>::from_column_slice(self.h.as_slice());
        let p = SMatrix::<f64, N, N>::from_column_slice(self.p.as_slice());
        let r = SMatrix::<f64, M, M>::from_column_slice(self.r.as_slice());
        let y = SVector::<f64, M>::from_column_slice(z.as_slice())
            - h * SVector::<f64, N>::from_column_slice(self.x.as_slice());
        let pht = p * h.transpose();
        let mut s = h * pht + r;
        symmetrize(&mut s);
        ensure_finite_vector("innovation", &y)?;
        ensure_finite_matrix("innovation covariance", &s)?;
        let factor = s.cholesky().ok_or(FilterError::SingularInnovation)?;
        let l = factor.l_dirty();
        let whitened = l
            .solve_lower_triangular(&y)
            .ok_or(FilterError::SingularInnovation)?;
        let squared_distance = whitened.norm_squared();
        let log_determinant = 2.0 * l.diagonal().iter().map(|value| value.ln()).sum::<f64>();
        let log_likelihood = -0.5
            * (M as f64 * (2.0 * std::f64::consts::PI).ln() + log_determinant + squared_distance);
        if !squared_distance.is_finite() || !log_likelihood.is_finite() {
            return Err(FilterError::Numerical("innovation diagnostics overflowed"));
        }
        Ok(SmallInnovation {
            residual: y,
            covariance: s,
            cross_covariance: pht,
            factor,
            mahalanobis_squared: squared_distance,
            log_likelihood,
        })
    }

    fn correct_small<const N: usize, const M: usize>(
        &mut self,
        z: &DVector<f64>,
        max_mahalanobis_squared: Option<f64>,
        return_innovation: bool,
    ) -> Result<CorrectionResult, FilterError> {
        let prepared = self.prepare_small_innovation::<N, M>(z)?;
        let nis = prepared.mahalanobis_squared;
        let rejected = max_mahalanobis_squared.is_some_and(|limit| nis > limit);
        if !rejected {
            let h = SMatrix::<f64, M, N>::from_column_slice(self.h.as_slice());
            let r = SMatrix::<f64, M, M>::from_column_slice(self.r.as_slice());
            let p = SMatrix::<f64, N, N>::from_column_slice(self.p.as_slice());
            let k = prepared
                .factor
                .solve(&prepared.cross_covariance.transpose())
                .transpose();
            let x = SVector::<f64, N>::from_column_slice(self.x.as_slice()) + k * prepared.residual;
            let i_kh = SMatrix::<f64, N, N>::identity() - k * h;
            let mut posterior_p = i_kh * p * i_kh.transpose() + k * r * k.transpose();
            symmetrize(&mut posterior_p);
            ensure_finite_matrix("Kalman gain", &k)?;
            ensure_finite_vector("posterior state", &x)?;
            runtime_covariance("posterior covariance", &posterior_p)?;

            self.x_post.copy_from(&x);
            self.p_post.copy_from(&posterior_p);
            self.x.copy_from(&x);
            self.p.copy_from(&posterior_p);
            self.y.copy_from(&prepared.residual);
            self.s.copy_from(&prepared.covariance);
            self.k.copy_from(&k);
            self.log_likelihood = Some(prepared.log_likelihood);
            self.mahalanobis = Some(nis.sqrt());
        }
        Ok(CorrectionResult {
            status: if rejected {
                UpdateStatus::Rejected
            } else {
                UpdateStatus::Accepted
            },
            mahalanobis_squared: Some(nis),
            innovation: return_innovation.then(|| prepared.into_innovation()),
        })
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

fn ensure_finite_vector<R: Dim, S: Storage<f64, R, U1>>(
    name: &'static str,
    x: &Matrix<f64, R, U1, S>,
) -> Result<(), FilterError> {
    if x.iter().any(|value| !value.is_finite()) {
        return Err(FilterError::NonFinite(name));
    }
    Ok(())
}

pub(crate) fn ensure_finite_matrix<R: Dim, C: Dim, S: Storage<f64, R, C>>(
    name: &'static str,
    a: &Matrix<f64, R, C, S>,
) -> Result<(), FilterError> {
    if a.iter().any(|value| !value.is_finite()) {
        return Err(FilterError::NonFinite(name));
    }
    Ok(())
}

fn max_abs<R: Dim, C: Dim, S: Storage<f64, R, C>>(a: &Matrix<f64, R, C, S>) -> f64 {
    a.iter()
        .fold(0.0_f64, |current, value| current.max(value.abs()))
}

fn symmetrize<D: Dim, S: StorageMut<f64, D, D>>(a: &mut Matrix<f64, D, D, S>) {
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

fn runtime_covariance<D: Dim, S: Storage<f64, D, D>>(
    name: &'static str,
    a: &Matrix<f64, D, D, S>,
) -> Result<(), FilterError> {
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

    fn assert_filter_identical(actual: &KalmanFilter, expected: &KalmanFilter) {
        assert_eq!(actual.x, expected.x);
        assert_eq!(actual.p, expected.p);
        assert_eq!(actual.f, expected.f);
        assert_eq!(actual.q, expected.q);
        assert_eq!(actual.h, expected.h);
        assert_eq!(actual.r, expected.r);
        assert_eq!(actual.x_prior, expected.x_prior);
        assert_eq!(actual.p_prior, expected.p_prior);
        assert_eq!(actual.x_post, expected.x_post);
        assert_eq!(actual.p_post, expected.p_post);
        assert_eq!(actual.y, expected.y);
        assert_eq!(actual.s, expected.s);
        assert_eq!(actual.k, expected.k);
        assert_eq!(actual.log_likelihood, expected.log_likelihood);
        assert_eq!(actual.mahalanobis, expected.mahalanobis);
    }

    const SMALL_DIMENSIONS: [(usize, usize); 5] = [(1, 1), (2, 1), (4, 2), (6, 3), (6, 4)];

    fn dense_filter(n: usize, m: usize) -> KalmanFilter {
        let mut f = DMatrix::identity(n, n);
        for index in 1..n {
            f[(index - 1, index)] = 0.04;
        }
        let h = DMatrix::from_fn(m, n, |row, col| {
            if row == col {
                1.0
            } else {
                0.03 * (row + col + 1) as f64
            }
        });
        KalmanFilter::new(
            DVector::from_fn(n, |index, _| index as f64 * 0.1),
            DMatrix::identity(n, n) * 2.0 + DMatrix::from_element(n, n, 0.15),
            f,
            DMatrix::identity(n, n) * 0.02,
            h,
            DMatrix::identity(m, m) * 0.3 + DMatrix::from_element(m, m, 0.04),
        )
        .unwrap()
    }

    fn assert_close(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (index, (&a, &b)) in actual.iter().zip(expected).enumerate() {
            let tolerance = 2e-11 * (1.0 + a.abs().max(b.abs()));
            assert!(
                (a - b).abs() <= tolerance,
                "entry {index}: actual {a:e}, expected {b:e}, tolerance {tolerance:e}"
            );
        }
    }

    fn assert_filter_close(actual: &KalmanFilter, expected: &KalmanFilter) {
        for (a, b) in [
            (actual.x.as_slice(), expected.x.as_slice()),
            (actual.p.as_slice(), expected.p.as_slice()),
            (actual.x_prior.as_slice(), expected.x_prior.as_slice()),
            (actual.p_prior.as_slice(), expected.p_prior.as_slice()),
            (actual.x_post.as_slice(), expected.x_post.as_slice()),
            (actual.p_post.as_slice(), expected.p_post.as_slice()),
            (actual.y.as_slice(), expected.y.as_slice()),
            (actual.s.as_slice(), expected.s.as_slice()),
            (actual.k.as_slice(), expected.k.as_slice()),
        ] {
            assert_close(a, b);
        }
        for (a, b) in [
            (actual.log_likelihood, expected.log_likelihood),
            (actual.mahalanobis, expected.mahalanobis),
        ] {
            match (a, b) {
                (Some(a), Some(b)) => assert_close(&[a], &[b]),
                (None, None) => (),
                _ => panic!("diagnostic presence differs"),
            }
        }
        assert_eq!(actual.f, expected.f);
        assert_eq!(actual.q, expected.q);
        assert_eq!(actual.h, expected.h);
        assert_eq!(actual.r, expected.r);
    }

    #[test]
    fn small_paths_match_dynamic_with_controls_model_changes_missing_and_rejected_inputs() {
        for (n, m) in SMALL_DIMENSIONS {
            let mut actual = dense_filter(n, m);
            let mut expected = actual.clone();
            let b = DMatrix::from_fn(n, 2, |row, col| 0.01 * (row + col + 1) as f64);
            for step in 0..96 {
                if step == 31 {
                    let f = &actual.f * 0.99;
                    let q = &actual.q * 1.3;
                    let h = &actual.h * 0.91;
                    let r = &actual.r * 1.2;
                    actual.set_process_model(f.clone(), q.clone()).unwrap();
                    expected.set_process_model(f, q).unwrap();
                    actual.set_measurement_model(h.clone(), r.clone()).unwrap();
                    expected.set_measurement_model(h, r).unwrap();
                }
                let u = DVector::from_vec(vec![(step as f64 * 0.03).sin(), -0.2]);
                let alpha = 1.0 + (step % 3) as f64 * 0.001;
                actual.predict(Some(&u), Some(&b), alpha).unwrap();
                // Explicit dynamic methods bypass production dispatch, giving
                // an independently evaluated reference for every fast pair.
                expected
                    .predict_dynamic(Some(&u), Some(&b), alpha * alpha)
                    .unwrap();
                assert_filter_close(&actual, &expected);
                if step % 11 == 3 {
                    assert_eq!(
                        actual.update_gated(None, Some(20.0)).unwrap().status,
                        UpdateStatus::Missing
                    );
                    expected.record_missing_observation();
                } else {
                    let z = DVector::from_fn(m, |index, _| {
                        (step as f64 * 0.02 + index as f64 * 0.1).cos()
                            + if step % 13 == 7 { 25.0 } else { 0.0 }
                    });
                    let candidate = actual.innovation(&z).unwrap();
                    let reference = expected.prepare_innovation(&z).unwrap().innovation;
                    assert_close(candidate.residual.as_slice(), reference.residual.as_slice());
                    assert_close(
                        candidate.covariance.as_slice(),
                        reference.covariance.as_slice(),
                    );
                    assert_close(
                        &[candidate.mahalanobis_squared, candidate.log_likelihood],
                        &[reference.mahalanobis_squared, reference.log_likelihood],
                    );
                    let outcome = actual.update_gated(Some(&z), Some(20.0)).unwrap();
                    let reference = expected.correct_dynamic(&z, Some(20.0), true).unwrap();
                    assert_eq!(outcome.status, reference.status);
                }
                assert_filter_close(&actual, &expected);
            }
        }
    }

    #[test]
    fn small_paths_preserve_semidefinite_and_ill_conditioned_covariances() {
        for (n, m) in SMALL_DIMENSIONS {
            for zero_measurement_noise in [false, true] {
                let mut p = DMatrix::zeros(n, n);
                let mut h = DMatrix::zeros(m, n);
                for index in 0..m {
                    // A 1e12 diagonal condition ratio when m > 1; remaining
                    // state components are exactly zero-variance directions.
                    p[(index, index)] = 10.0_f64
                        .powf(-6.0 + 12.0 * index as f64 / m.saturating_sub(1).max(1) as f64);
                    h[(index, index)] = 1.0;
                }
                let r = if zero_measurement_noise {
                    DMatrix::zeros(m, m)
                } else {
                    DMatrix::identity(m, m) * 1e-9
                };
                let mut actual = KalmanFilter::new(
                    DVector::zeros(n),
                    p,
                    DMatrix::identity(n, n),
                    DMatrix::zeros(n, n),
                    h,
                    r,
                )
                .unwrap();
                let mut expected = actual.clone();
                let z = DVector::from_fn(m, |index, _| (index as f64 + 1.0) * 1e-4);
                actual.predict(None, None, 1.0).unwrap();
                expected.predict_dynamic(None, None, 1.0).unwrap();
                actual.update(Some(&z)).unwrap();
                expected.correct_dynamic(&z, None, false).unwrap();
                assert_filter_close(&actual, &expected);
                assert!(actual.p.diagonal().iter().all(|value| *value >= 0.0));
                if zero_measurement_noise {
                    assert!(actual.p.amax() < 1e-20);
                }
            }
        }
    }

    #[test]
    fn summary_apis_match_owned_outputs_and_do_not_change_observation_semantics() {
        for (n, m) in SMALL_DIMENSIONS.into_iter().chain([(3, 2), (9, 3)]) {
            let template = dense_filter(n, m);
            let z = DVector::from_element(m, 0.3);
            let candidate = template.innovation(&z).unwrap();
            let before = template.clone();
            assert_eq!(
                template.innovation_summary(&z).unwrap(),
                (candidate.mahalanobis_squared, candidate.log_likelihood),
            );
            assert_filter_identical(&template, &before);
            for (observation, limit) in [
                (Some(&z), None),
                (Some(&z), Some(0.0)),
                (Some(&z), Some(candidate.mahalanobis_squared)),
                (None, Some(0.0)),
            ] {
                let mut full = template.clone();
                let mut summary = template.clone();
                let output = full.update_gated(observation, limit).unwrap();
                let short = summary.update_gated_summary(observation, limit).unwrap();
                assert_eq!(
                    short,
                    (
                        output.status,
                        output.innovation.map(|value| value.mahalanobis_squared)
                    )
                );
                assert_filter_identical(&summary, &full);
            }
            let mut filter = template.clone();
            for limit in [f64::NAN, f64::INFINITY, -1.0] {
                assert!(filter.update_gated_summary(Some(&z), Some(limit)).is_err());
                assert!(filter.update_gated_summary(None, Some(limit)).is_err());
                assert_filter_identical(&filter, &template);
            }
            for invalid in [DVector::zeros(m + 1), DVector::from_element(m, f64::NAN)] {
                assert!(filter.innovation_summary(&invalid).is_err());
                assert!(filter.update_gated_summary(Some(&invalid), None).is_err());
                assert_filter_identical(&filter, &template);
            }
        }
    }

    #[test]
    fn small_paths_leave_every_field_unchanged_on_numerical_failure() {
        for (n, m) in SMALL_DIMENSIONS {
            let mut singular = dense_filter(n, m);
            singular
                .reset(DVector::zeros(n), DMatrix::zeros(n, n))
                .unwrap();
            singular
                .set_measurement_model(singular.h.clone(), DMatrix::zeros(m, m))
                .unwrap();
            let before = singular.clone();
            assert_eq!(
                singular.update(Some(&DVector::zeros(m))),
                Err(FilterError::SingularInnovation)
            );
            assert_eq!(
                singular.innovation_summary(&DVector::zeros(m)),
                Err(FilterError::SingularInnovation)
            );
            assert_filter_identical(&singular, &before);

            let mut overflow = dense_filter(n, m);
            let mut f = overflow.f.clone();
            f[(0, 0)] = f64::MAX;
            overflow.set_process_model(f, overflow.q.clone()).unwrap();
            let before = overflow.clone();
            assert!(overflow.predict(None, None, 1.0).is_err());
            assert_filter_identical(&overflow, &before);

            // S and NIS are finite here, but K*y added to x overflows. This
            // exercises failure after factorization and gain computation.
            let mut x = DVector::zeros(n);
            x[0] = 1e308;
            let mut p = DMatrix::identity(n, n);
            p[(0, 0)] = 1e308;
            let mut h = DMatrix::zeros(m, n);
            for index in 0..m {
                h[(index, index)] = 1.0;
            }
            h[(0, 0)] = 1e-154;
            let mut overflow = KalmanFilter::new(
                x,
                p,
                DMatrix::identity(n, n),
                DMatrix::zeros(n, n),
                h,
                DMatrix::zeros(m, m),
            )
            .unwrap();
            let before = overflow.clone();
            let mut z = DVector::zeros(m);
            z[0] = 1.9e154;
            assert!(overflow.innovation_summary(&z).is_ok());
            assert!(matches!(
                overflow.update(Some(&z)),
                Err(FilterError::NonFinite("posterior state"))
            ));
            assert_filter_identical(&overflow, &before);
        }
    }

    #[test]
    fn scalar_innovation_is_analytic_and_nonmutating() {
        let mut filter = scalar_filter(3.0, 0.0, 1.0);
        filter
            .reset(
                DVector::from_vec(vec![2.0]),
                DMatrix::from_element(1, 1, 3.0),
            )
            .unwrap();
        let before = filter.clone();
        let diagnostic = filter.innovation(&DVector::from_vec(vec![4.0])).unwrap();
        assert_eq!(diagnostic.residual[0], 2.0);
        assert_eq!(diagnostic.covariance[(0, 0)], 4.0);
        assert_eq!(diagnostic.mahalanobis_squared, 1.0);
        let expected = -0.5 * ((8.0 * std::f64::consts::PI).ln() + 1.0);
        assert!((diagnostic.log_likelihood - expected).abs() < 1e-14);
        assert_filter_identical(&filter, &before);
    }

    #[test]
    fn correlated_innovation_uses_full_covariance() {
        let filter = KalmanFilter::new(
            DVector::from_vec(vec![1.0, -1.0]),
            DMatrix::from_row_slice(2, 2, &[2.0, 0.5, 0.5, 1.0]),
            DMatrix::identity(2, 2),
            DMatrix::zeros(2, 2),
            DMatrix::from_row_slice(2, 2, &[1.0, 1.0, 0.0, 1.0]),
            DMatrix::from_row_slice(2, 2, &[0.3, 0.1, 0.1, 0.4]),
        )
        .unwrap();
        let before = filter.clone();
        let diagnostic = filter
            .innovation(&DVector::from_vec(vec![2.0, 0.5]))
            .unwrap();
        let expected_s = DMatrix::from_row_slice(2, 2, &[4.3, 1.6, 1.6, 1.4]);
        assert!((&diagnostic.covariance - expected_s).amax() < 1e-14);
        assert_eq!(diagnostic.residual, DVector::from_vec(vec![2.0, 1.5]));
        // The analytic inverse of [[4.3,1.6],[1.6,1.4]] has determinant 3.46.
        let expected_nis = 5.675 / 3.46;
        assert!((diagnostic.mahalanobis_squared - expected_nis).abs() < 1e-14);
        let expected_log =
            -0.5 * (2.0 * (2.0 * std::f64::consts::PI).ln() + 3.46_f64.ln() + expected_nis);
        assert!((diagnostic.log_likelihood - expected_log).abs() < 1e-14);
        assert_filter_identical(&filter, &before);
    }

    #[test]
    fn gated_update_accepts_boundary_and_matches_ordinary_update() {
        let z = DVector::from_vec(vec![2.0]);
        for limit in [None, Some(1.0)] {
            let mut actual = scalar_filter(3.0, 0.0, 1.0);
            let mut expected = actual.clone();
            expected.update(Some(&z)).unwrap();
            let outcome = actual.update_gated(Some(&z), limit).unwrap();
            assert_eq!(outcome.status, UpdateStatus::Accepted);
            assert_eq!(outcome.innovation.unwrap().mahalanobis_squared, 1.0);
            assert_filter_identical(&actual, &expected);
        }
        let mut filter = scalar_filter(3.0, 0.0, 1.0);
        let outcome = filter
            .update_gated(Some(&DVector::zeros(1)), Some(0.0))
            .unwrap();
        assert_eq!(outcome.status, UpdateStatus::Accepted);
        assert_eq!(outcome.innovation.unwrap().mahalanobis_squared, 0.0);
    }

    #[test]
    fn rejected_observation_preserves_every_field_and_returns_diagnostics() {
        let mut filter = scalar_filter(1.0, 0.1, 1.0);
        filter.predict(None, None, 1.0).unwrap();
        filter.update(Some(&DVector::from_vec(vec![1.0]))).unwrap();
        filter.predict(None, None, 1.0).unwrap();
        let before = filter.clone();
        let z = DVector::from_vec(vec![100.0]);
        let expected = filter.innovation(&z).unwrap();
        let outcome = filter.update_gated(Some(&z), Some(4.0)).unwrap();
        assert_eq!(outcome.status, UpdateStatus::Rejected);
        assert_eq!(outcome.innovation, Some(expected));
        assert_filter_identical(&filter, &before);
    }

    #[test]
    fn invalid_gates_and_candidate_measurements_are_atomic() {
        let mut filter = scalar_filter(1.0, 0.1, 1.0);
        filter.update(Some(&DVector::from_vec(vec![1.0]))).unwrap();
        let before = filter.clone();
        let z = DVector::from_vec(vec![2.0]);
        for limit in [-0.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(filter.update_gated(Some(&z), Some(limit)).is_err());
            assert_filter_identical(&filter, &before);
            assert!(filter.update_gated(None, Some(limit)).is_err());
            assert_filter_identical(&filter, &before);
        }
        for invalid in [
            DVector::zeros(2),
            DVector::from_vec(vec![f64::NAN]),
            DVector::from_vec(vec![f64::INFINITY]),
        ] {
            assert!(filter.innovation(&invalid).is_err());
            assert!(filter.update_gated(Some(&invalid), Some(1.0)).is_err());
            assert_filter_identical(&filter, &before);
        }
        let mut singular = scalar_filter(0.0, 0.0, 0.0);
        let before = singular.clone();
        assert_eq!(
            singular.innovation(&z),
            Err(FilterError::SingularInnovation)
        );
        assert_eq!(
            singular.update_gated(Some(&z), Some(0.0)),
            Err(FilterError::SingularInnovation)
        );
        assert_filter_identical(&singular, &before);
    }

    #[test]
    fn gated_missing_observation_matches_existing_semantics() {
        let mut filter = scalar_filter(1.0, 0.1, 1.0);
        filter.update(Some(&DVector::from_vec(vec![2.0]))).unwrap();
        filter.predict(None, None, 1.0).unwrap();
        let mut expected = filter.clone();
        expected.update(None).unwrap();
        let outcome = filter.update_gated(None, Some(0.0)).unwrap();
        assert_eq!(outcome.status, UpdateStatus::Missing);
        assert_eq!(outcome.innovation, None);
        assert_filter_identical(&filter, &expected);
        assert_ne!(filter.s()[(0, 0)], 0.0);
        assert_ne!(filter.k()[(0, 0)], 0.0);
    }

    #[test]
    fn model_setters_validate_pairs_before_committing() {
        let mut filter = scalar_filter(1.0, 0.1, 1.0);
        filter.update(Some(&DVector::from_vec(vec![2.0]))).unwrap();
        let before = filter.clone();
        for invalid in [
            DMatrix::identity(2, 2),
            DMatrix::from_element(1, 1, -1.0),
            DMatrix::from_element(1, 1, f64::NAN),
        ] {
            assert!(filter
                .set_process_model(DMatrix::from_element(1, 1, 2.0), invalid.clone())
                .is_err());
            assert_filter_identical(&filter, &before);
            assert!(filter
                .set_measurement_model(DMatrix::from_element(1, 1, 2.0), invalid)
                .is_err());
            assert_filter_identical(&filter, &before);
        }
        for invalid in [
            DMatrix::identity(2, 2),
            DMatrix::from_element(1, 1, f64::INFINITY),
        ] {
            assert!(filter
                .set_process_model(invalid.clone(), DMatrix::identity(1, 1))
                .is_err());
            assert_filter_identical(&filter, &before);
            assert!(filter
                .set_measurement_model(invalid, DMatrix::identity(1, 1))
                .is_err());
            assert_filter_identical(&filter, &before);
        }
    }

    #[test]
    fn changed_models_drive_subsequent_prediction_and_correction() {
        let mut filter = scalar_filter(2.0, 0.0, 1.0);
        filter
            .reset(
                DVector::from_vec(vec![1.0]),
                DMatrix::from_element(1, 1, 2.0),
            )
            .unwrap();
        let before = filter.clone();
        filter
            .set_process_model(
                DMatrix::from_element(1, 1, 2.0),
                DMatrix::from_element(1, 1, 0.25),
            )
            .unwrap();
        filter
            .set_measurement_model(
                DMatrix::from_element(1, 1, 2.0),
                DMatrix::from_element(1, 1, 0.5),
            )
            .unwrap();
        assert_eq!(filter.x(), before.x());
        assert_eq!(filter.p(), before.p());
        assert_eq!(filter.x_prior(), before.x_prior());
        assert_eq!(filter.x_post(), before.x_post());
        filter.predict(None, None, 1.0).unwrap();
        assert_eq!(filter.x()[0], 2.0);
        assert_eq!(filter.p()[(0, 0)], 8.25);
        filter.update(Some(&DVector::from_vec(vec![5.0]))).unwrap();
        assert!((filter.x()[0] - (2.0 + 16.5 / 33.5)).abs() < 1e-14);
        assert!((filter.p()[(0, 0)] - 8.25 * 0.5 / 33.5).abs() < 1e-14);
    }

    #[test]
    fn reset_retains_models_and_clears_observation_history_atomically() {
        let mut filter = scalar_filter(1.0, 0.1, 2.0);
        filter
            .set_process_model(
                DMatrix::from_element(1, 1, 2.0),
                DMatrix::from_element(1, 1, 0.25),
            )
            .unwrap();
        filter.predict(None, None, 1.0).unwrap();
        filter.update(Some(&DVector::from_vec(vec![2.0]))).unwrap();
        let before = filter.clone();
        for (x, p) in [
            (DVector::zeros(2), DMatrix::identity(1, 1)),
            (DVector::from_vec(vec![f64::NAN]), DMatrix::identity(1, 1)),
            (DVector::zeros(1), DMatrix::identity(2, 2)),
            (DVector::zeros(1), DMatrix::from_element(1, 1, -1.0)),
        ] {
            assert!(filter.reset(x, p).is_err());
            assert_filter_identical(&filter, &before);
        }
        let x = DVector::from_vec(vec![7.0]);
        let p = DMatrix::from_element(1, 1, 4.0);
        let expected = KalmanFilter::new(
            x.clone(),
            p.clone(),
            before.f.clone(),
            before.q.clone(),
            before.h.clone(),
            before.r.clone(),
        )
        .unwrap();
        filter.reset(x, p).unwrap();
        assert_filter_identical(&filter, &expected);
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

//! Python is a thin boundary; native batch loops run while detached from Python.
use crate::{kalman, noise, KalmanFilter};
use nalgebra::{DMatrix, DVector};
use numpy::ndarray::{Array2, Array3};
use numpy::{IntoPyArray, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, ToPyArray};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn err(e: kalman::FilterError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn vector(a: PyReadonlyArray1<'_, f64>) -> DVector<f64> {
    let view = a.as_array();
    DVector::from_iterator(view.len(), view.iter().copied())
}

fn matrix(a: PyReadonlyArray2<'_, f64>) -> DMatrix<f64> {
    let view = a.as_array();
    DMatrix::from_row_iterator(view.nrows(), view.ncols(), view.iter().copied())
}

fn array2<'py>(py: Python<'py>, m: &DMatrix<f64>) -> Bound<'py, numpy::PyArray2<f64>> {
    Array2::from_shape_fn((m.nrows(), m.ncols()), |(i, j)| m[(i, j)]).into_pyarray(py)
}

fn vectors<'py>(
    py: Python<'py>,
    xs: &[DVector<f64>],
    n: usize,
) -> Bound<'py, numpy::PyArray3<f64>> {
    Array3::from_shape_fn((xs.len(), n, 1), |(t, i, _)| xs[t][i]).into_pyarray(py)
}

fn matrices<'py>(
    py: Python<'py>,
    ps: &[DMatrix<f64>],
    n: usize,
) -> Bound<'py, numpy::PyArray3<f64>> {
    Array3::from_shape_fn((ps.len(), n, n), |(t, i, j)| ps[t][(i, j)]).into_pyarray(py)
}

fn state_dict<'py>(py: Python<'py>, f: &KalmanFilter) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("x", f.x().as_slice().to_pyarray(py))?;
    d.set_item("P", array2(py, f.p()))?;
    d.set_item("x_prior", f.x_prior().as_slice().to_pyarray(py))?;
    d.set_item("P_prior", array2(py, f.p_prior()))?;
    d.set_item("x_post", f.x_post().as_slice().to_pyarray(py))?;
    d.set_item("P_post", array2(py, f.p_post()))?;
    d.set_item("y", f.y().as_slice().to_pyarray(py))?;
    d.set_item("S", array2(py, f.s()))?;
    d.set_item("K", array2(py, f.k()))?;
    d.set_item("log_likelihood", f.log_likelihood())?;
    d.set_item("mahalanobis", f.mahalanobis())?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (x, p, f, q, h, r, zs, missing, alpha=1.0, update_first=false, b=None, us=None))]
#[allow(clippy::too_many_arguments)]
fn run_batch<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray2<'py, f64>,
    f: PyReadonlyArray2<'py, f64>,
    q: PyReadonlyArray2<'py, f64>,
    h: PyReadonlyArray2<'py, f64>,
    r: PyReadonlyArray2<'py, f64>,
    zs: PyReadonlyArray2<'py, f64>,
    missing: Vec<bool>,
    alpha: f64,
    update_first: bool,
    b: Option<PyReadonlyArray2<'py, f64>>,
    us: Option<PyReadonlyArray2<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = vector(x);
    let n = x.len();
    let (p, f, q, h, r) = (matrix(p), matrix(f), matrix(q), matrix(h), matrix(r));
    let zview = zs.as_array();
    if missing.len() != zview.nrows() || zview.ncols() != h.nrows() {
        return Err(PyValueError::new_err(
            "measurements or missing mask have the wrong shape",
        ));
    }
    if zview.iter().any(|v| !v.is_finite()) {
        return Err(PyValueError::new_err(
            "measurements must be finite; use None for a missing observation",
        ));
    }
    let measurements: Vec<Option<DVector<f64>>> = zview
        .outer_iter()
        .zip(missing)
        .map(|(row, absent)| {
            (!absent).then(|| DVector::from_iterator(row.len(), row.iter().copied()))
        })
        .collect();
    let b = b.map(matrix);
    let controls: Option<Vec<DVector<f64>>> = us.map(|a| {
        a.as_array()
            .outer_iter()
            .map(|row| DVector::from_iterator(row.len(), row.iter().copied()))
            .collect()
    });
    // All inputs are owned before detaching: no borrowed NumPy memory can race
    // with Python writes while Rust is working.
    let (result, filter) = py
        .detach(move || {
            let mut filter = KalmanFilter::new(x, p, f, q, h, r)?;
            let result = filter.batch_filter(
                &measurements,
                alpha,
                update_first,
                b.as_ref(),
                controls.as_deref(),
            )?;
            Ok::<_, kalman::FilterError>((result, filter))
        })
        .map_err(err)?;
    let d = state_dict(py, &filter)?;
    d.set_item("means", vectors(py, &result.means, n))?;
    d.set_item("covariances", matrices(py, &result.covariances, n))?;
    d.set_item("predicted_means", vectors(py, &result.predicted_means, n))?;
    d.set_item(
        "predicted_covariances",
        matrices(py, &result.predicted_covariances, n),
    )?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (x, p, f, q, alpha=1.0, b=None, u=None))]
#[allow(clippy::too_many_arguments)]
fn predict_once<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray2<'py, f64>,
    f: PyReadonlyArray2<'py, f64>,
    q: PyReadonlyArray2<'py, f64>,
    alpha: f64,
    b: Option<PyReadonlyArray2<'py, f64>>,
    u: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = vector(x);
    let n = x.len();
    let mut filter = KalmanFilter::new(
        x,
        matrix(p),
        matrix(f),
        matrix(q),
        DMatrix::zeros(1, n),
        DMatrix::identity(1, 1),
    )
    .map_err(err)?;
    let b = b.map(matrix);
    let u = u.map(vector);
    filter.predict(u.as_ref(), b.as_ref(), alpha).map_err(err)?;
    state_dict(py, &filter)
}

#[pyfunction]
fn update_once<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray2<'py, f64>,
    h: PyReadonlyArray2<'py, f64>,
    r: PyReadonlyArray2<'py, f64>,
    z: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = vector(x);
    let n = x.len();
    let mut filter = KalmanFilter::new(
        x,
        matrix(p),
        DMatrix::identity(n, n),
        DMatrix::zeros(n, n),
        matrix(h),
        matrix(r),
    )
    .map_err(err)?;
    filter.update(Some(&vector(z))).map_err(err)?;
    state_dict(py, &filter)
}

#[pyfunction]
#[pyo3(signature = (dim, dt=1.0, var=1.0, block_size=1, order_by_dim=true))]
fn white_noise(
    py: Python<'_>,
    dim: usize,
    dt: f64,
    var: f64,
    block_size: usize,
    order_by_dim: bool,
) -> PyResult<Bound<'_, numpy::PyArray2<f64>>> {
    let q = noise::q_discrete_white_noise(dim, dt, var, block_size, order_by_dim).map_err(err)?;
    Ok(array2(py, &q))
}

#[pyfunction]
#[pyo3(signature = (dim, dt=1.0, spectral_density=1.0, block_size=1, order_by_dim=true))]
fn continuous_white_noise(
    py: Python<'_>,
    dim: usize,
    dt: f64,
    spectral_density: f64,
    block_size: usize,
    order_by_dim: bool,
) -> PyResult<Bound<'_, numpy::PyArray2<f64>>> {
    let q = noise::q_continuous_white_noise(dim, dt, spectral_density, block_size, order_by_dim)
        .map_err(err)?;
    Ok(array2(py, &q))
}

/// Owned streaming state. NumPy inputs and outputs never alias the filter.
#[pyclass(name = "_StreamingFilter", module = "filterpy_rust._core")]
struct PyStreamingFilter {
    inner: KalmanFilter,
}

#[pymethods]
impl PyStreamingFilter {
    #[new]
    fn new(
        x: PyReadonlyArray1<'_, f64>,
        p: PyReadonlyArray2<'_, f64>,
        f: PyReadonlyArray2<'_, f64>,
        q: PyReadonlyArray2<'_, f64>,
        h: PyReadonlyArray2<'_, f64>,
        r: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: KalmanFilter::new(
                vector(x),
                matrix(p),
                matrix(f),
                matrix(q),
                matrix(h),
                matrix(r),
            )
            .map_err(err)?,
        })
    }

    #[pyo3(signature = (u=None, b=None, alpha=1.0))]
    fn predict(
        &mut self,
        u: Option<PyReadonlyArray1<'_, f64>>,
        b: Option<PyReadonlyArray2<'_, f64>>,
        alpha: f64,
    ) -> PyResult<()> {
        let u = u.map(vector);
        let b = b.map(matrix);
        self.inner
            .predict(u.as_ref(), b.as_ref(), alpha)
            .map_err(err)
    }

    #[pyo3(signature = (z, max_mahalanobis_squared=None))]
    fn update(
        &mut self,
        z: Option<PyReadonlyArray1<'_, f64>>,
        max_mahalanobis_squared: Option<f64>,
    ) -> PyResult<(&'static str, Option<f64>)> {
        let z = z.map(vector);
        let result = self
            .inner
            .update_gated(z.as_ref(), max_mahalanobis_squared)
            .map_err(err)?;
        let status = match result.status {
            kalman::UpdateStatus::Accepted => "accepted",
            kalman::UpdateStatus::Rejected => "rejected",
            kalman::UpdateStatus::Missing => "missing",
        };
        Ok((
            status,
            result.innovation.map(|value| value.mahalanobis_squared),
        ))
    }

    fn innovation<'py>(
        &self,
        py: Python<'py>,
        z: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let value = self.inner.innovation(&vector(z)).map_err(err)?;
        let result = PyDict::new(py);
        result.set_item("residual", value.residual.as_slice().to_pyarray(py))?;
        result.set_item("covariance", array2(py, &value.covariance))?;
        result.set_item("mahalanobis_squared", value.mahalanobis_squared)?;
        result.set_item("log_likelihood", value.log_likelihood)?;
        Ok(result)
    }

    fn set_process_model(
        &mut self,
        f: PyReadonlyArray2<'_, f64>,
        q: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<()> {
        self.inner
            .set_process_model(matrix(f), matrix(q))
            .map_err(err)
    }

    fn set_measurement_model(
        &mut self,
        h: PyReadonlyArray2<'_, f64>,
        r: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<()> {
        self.inner
            .set_measurement_model(matrix(h), matrix(r))
            .map_err(err)
    }

    fn reset(
        &mut self,
        x: PyReadonlyArray1<'_, f64>,
        p: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<()> {
        self.inner.reset(vector(x), matrix(p)).map_err(err)
    }

    #[getter]
    fn x<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<f64>> {
        self.inner.x().as_slice().to_pyarray(py)
    }

    #[getter]
    fn p<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray2<f64>> {
        array2(py, self.inner.p())
    }

    #[getter]
    fn f<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray2<f64>> {
        array2(py, self.inner.f())
    }

    #[getter]
    fn q<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray2<f64>> {
        array2(py, self.inner.q())
    }

    #[getter]
    fn h<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray2<f64>> {
        array2(py, self.inner.h())
    }

    #[getter]
    fn r<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray2<f64>> {
        array2(py, self.inner.r())
    }

    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        state_dict(py, &self.inner)
    }
}

#[pyfunction]
fn smooth<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray2<'py, f64>,
    ps: PyReadonlyArray3<'py, f64>,
    f: PyReadonlyArray2<'py, f64>,
    q: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let view = xs.as_array();
    let n = view.ncols();
    let xs: Vec<_> = view
        .outer_iter()
        .map(|v| DVector::from_iterator(n, v.iter().copied()))
        .collect();
    let view = ps.as_array();
    if view.shape() != [xs.len(), n, n] {
        return Err(PyValueError::new_err(
            "smoother covariance shape must be (T, N, N)",
        ));
    }
    let ps: Vec<_> = view
        .outer_iter()
        .map(|m| DMatrix::from_row_iterator(n, n, m.iter().copied()))
        .collect();
    let (f, q) = (matrix(f), matrix(q));
    let result = py
        .detach(move || kalman::rts_smoother(&xs, &ps, &f, &q))
        .map_err(err)?;
    let d = PyDict::new(py);
    d.set_item("means", vectors(py, &result.means, n))?;
    d.set_item("covariances", matrices(py, &result.covariances, n))?;
    d.set_item("gains", matrices(py, &result.gains, n))?;
    d.set_item(
        "predicted_covariances",
        matrices(py, &result.predicted_covariances, n),
    )?;
    Ok(d)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::python_sensor::register(m)?;
    #[cfg(feature = "tracking")]
    crate::python_tracking::register(m)?;
    m.add_class::<PyStreamingFilter>()?;
    m.add_function(wrap_pyfunction!(run_batch, m)?)?;
    m.add_function(wrap_pyfunction!(predict_once, m)?)?;
    m.add_function(wrap_pyfunction!(update_once, m)?)?;
    m.add_function(wrap_pyfunction!(white_noise, m)?)?;
    m.add_function(wrap_pyfunction!(continuous_white_noise, m)?)?;
    m.add_function(wrap_pyfunction!(smooth, m)?)?;
    Ok(())
}

//! Python boundary for timestamped scalar sensor estimation.
use crate::sensor::{
    ReacquisitionPolicy, RecoveryAction, RecoveryReason, ScalarSensorConfig, ScalarSensorFilter,
    SensorFreshness, SensorHealth, SensorUpdateStatus,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn health_dict<'py>(py: Python<'py>, health: &SensorHealth) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item(
        "freshness",
        match health.freshness {
            SensorFreshness::Unobserved => "unobserved",
            SensorFreshness::Fresh => "fresh",
            SensorFreshness::Stale => "stale",
        },
    )?;
    result.set_item("observation_age_s", health.observation_age_s)?;
    result.set_item("accepted_update_age_s", health.accepted_update_age_s)?;
    result.set_item("estimate_age_s", health.estimate_age_s)?;
    result.set_item(
        "rejections_since_acceptance",
        health.rejections_since_acceptance,
    )?;
    result.set_item("recovery_count", health.recovery_count)?;
    Ok(result)
}

#[pyclass(name = "_ScalarSensorFilter", module = "filterpy_rust._core")]
struct PyScalarSensorFilter {
    inner: ScalarSensorFilter,
}

#[pymethods]
impl PyScalarSensorFilter {
    #[new]
    #[pyo3(signature = (*, process_variance_rate, measurement_variance, stale_after_s, max_mahalanobis_squared=None, recovery=None))]
    fn new(
        process_variance_rate: f64,
        measurement_variance: f64,
        stale_after_s: f64,
        max_mahalanobis_squared: Option<f64>,
        recovery: Option<(usize, f64, f64, f64)>,
    ) -> PyResult<Self> {
        let recovery = recovery.map(
            |(min_rejections, min_duration_s, max_gap_s, max_measurement_span)| {
                ReacquisitionPolicy {
                    min_rejections,
                    min_duration_s,
                    max_gap_s,
                    max_measurement_span,
                }
            },
        );
        let config = ScalarSensorConfig {
            process_variance_rate,
            measurement_variance,
            stale_after_s,
            max_mahalanobis_squared,
            recovery,
        };
        Ok(Self {
            inner: ScalarSensorFilter::new(config)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
        })
    }

    #[pyo3(signature = (timestamp_s, measurement))]
    fn observe<'py>(
        &mut self,
        py: Python<'py>,
        timestamp_s: f64,
        measurement: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let value = self
            .inner
            .observe(timestamp_s, measurement)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let result = PyDict::new(py);
        result.set_item("timestamp_s", value.timestamp_s)?;
        result.set_item("measurement", value.measurement)?;
        result.set_item("estimate", value.estimate)?;
        result.set_item("variance", value.variance)?;
        result.set_item(
            "update_status",
            match value.update_status {
                SensorUpdateStatus::Initialized => "initialized",
                SensorUpdateStatus::Accepted => "accepted",
                SensorUpdateStatus::Rejected => "rejected",
                SensorUpdateStatus::Missing => "missing",
            },
        )?;
        result.set_item("mahalanobis_squared", value.mahalanobis_squared)?;
        result.set_item(
            "recovery_action",
            match value.recovery_action {
                RecoveryAction::None => "none",
                RecoveryAction::Reinitialized => "reinitialized",
            },
        )?;
        result.set_item(
            "recovery_reason",
            value.recovery_reason.map(|reason| match reason {
                RecoveryReason::ConsistentRejections => "consistent_rejections",
            }),
        )?;
        result.set_item("recovery_rejections", value.recovery_rejections)?;
        result.set_item(
            "estimate_age_before_update_s",
            value.estimate_age_before_update_s,
        )?;
        result.set_item("health", health_dict(py, &value.health)?)?;
        Ok(result)
    }

    fn health_at<'py>(&self, py: Python<'py>, timestamp_s: f64) -> PyResult<Bound<'py, PyDict>> {
        let value = self
            .inner
            .health_at(timestamp_s)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        health_dict(py, &value)
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyScalarSensorFilter>()
}

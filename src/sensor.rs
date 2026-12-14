//! Timestamped estimation for a scalar sensor whose state and measurement share
//! the same units. The model is a random walk: F = H = 1 and Q = q * dt.
//!
//! Recovery is disabled unless explicitly configured. A consistent sequence of
//! rejected readings can reinitialize this scalar state from its latest reading;
//! that rule is not a diagnosis of a process change or sensor fault. Rejection
//! evidence, acceptance history and recovery actions remain separate.

use crate::{FilterError, KalmanFilter, UpdateStatus};
use nalgebra::{DMatrix, DVector};

/// Conditions that a sequence of adjacent rejected events must all satisfy.
///
/// Every residual must have the same nonzero sign, each adjacent time gap must
/// be at most `max_gap_s`, and the entire candidate window's measurement span
/// must be at most `max_measurement_span`. Missing input clears the candidate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReacquisitionPolicy {
    pub min_rejections: usize,
    pub min_duration_s: f64,
    pub max_gap_s: f64,
    /// Maximum peak-to-peak span, in the measurement's units.
    pub max_measurement_span: f64,
}

/// Immutable configuration for a timestamped scalar random-walk estimator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScalarSensorConfig {
    /// Variance per second, in measurement-unit squared / second.
    pub process_variance_rate: f64,
    /// Measurement variance R, in measurement-unit squared; strictly positive.
    pub measurement_variance: f64,
    /// An estimate becomes stale when its incorporated-measurement age reaches
    /// this positive number of seconds.
    pub stale_after_s: f64,
    /// Optional nonnegative normalized innovation squared (NIS) threshold.
    pub max_mahalanobis_squared: Option<f64>,
    /// Optional scalar reinitialization policy; requires an enabled gate.
    pub recovery: Option<ReacquisitionPolicy>,
}

impl ScalarSensorConfig {
    fn validate(&self) -> Result<(), FilterError> {
        nonnegative(
            self.process_variance_rate,
            "process_variance_rate must be finite and nonnegative",
        )?;
        positive(
            self.measurement_variance,
            "measurement_variance must be finite and positive",
        )?;
        positive(
            self.stale_after_s,
            "stale_after_s must be finite and positive",
        )?;
        if let Some(limit) = self.max_mahalanobis_squared {
            nonnegative(
                limit,
                "max_mahalanobis_squared must be finite and nonnegative",
            )?;
        }
        if let Some(policy) = self.recovery {
            if self.max_mahalanobis_squared.is_none() {
                return Err(FilterError::InvalidParameter(
                    "recovery requires an enabled innovation gate",
                ));
            }
            if policy.min_rejections < 2 {
                return Err(FilterError::InvalidParameter(
                    "min_rejections must be at least two",
                ));
            }
            positive(
                policy.min_duration_s,
                "min_duration_s must be finite and positive",
            )?;
            positive(policy.max_gap_s, "max_gap_s must be finite and positive")?;
            positive(
                policy.max_measurement_span,
                "max_measurement_span must be finite and positive",
            )?;
        }
        Ok(())
    }
}

/// Whether an estimate has incorporated a sufficiently recent measurement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SensorFreshness {
    Unobserved,
    Fresh,
    Stale,
}

/// The original measurement decision, before any separately reported recovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SensorUpdateStatus {
    Initialized,
    Accepted,
    Rejected,
    Missing,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecoveryAction {
    None,
    Reinitialized,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecoveryReason {
    ConsistentRejections,
}

/// Health at an explicit event-time timestamp. Ages are not processing latency
/// and the variance used by the estimator is not calibrated instrument accuracy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SensorHealth {
    pub freshness: SensorFreshness,
    /// Age of the last present reading, including rejected readings.
    pub observation_age_s: Option<f64>,
    /// Age of the last accepted Kalman correction. Initialization and recovery
    /// do not fabricate an accepted correction.
    pub accepted_update_age_s: Option<f64>,
    /// Age of the last measurement incorporated by initialization, acceptance,
    /// or explicitly configured reinitialization.
    pub estimate_age_s: Option<f64>,
    /// Missing input and recovery preserve this history; acceptance clears it.
    pub rejections_since_acceptance: u64,
    pub recovery_count: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SensorEstimate {
    pub timestamp_s: f64,
    pub measurement: Option<f64>,
    pub estimate: Option<f64>,
    pub variance: Option<f64>,
    pub update_status: SensorUpdateStatus,
    pub mahalanobis_squared: Option<f64>,
    pub recovery_action: RecoveryAction,
    pub recovery_reason: Option<RecoveryReason>,
    /// Size of the confirmed candidate window; zero when no recovery occurred.
    pub recovery_rejections: usize,
    pub estimate_age_before_update_s: Option<f64>,
    pub health: SensorHealth,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct RejectedWindow {
    first_timestamp_s: f64,
    last_timestamp_s: f64,
    minimum: f64,
    maximum: f64,
    residual_sign: i8,
    count: usize,
}

impl RejectedWindow {
    fn start(timestamp_s: f64, measurement: f64, residual_sign: i8) -> Self {
        Self {
            first_timestamp_s: timestamp_s,
            last_timestamp_s: timestamp_s,
            minimum: measurement,
            maximum: measurement,
            residual_sign,
            count: 1,
        }
    }
}

/// An owned scalar filter with event-time health and opt-in reinitialization.
///
/// The first finite observation initializes x = z and P = R exactly once. Until
/// then, missing events produce no estimate. Every successful event advances the
/// event timestamp; missing events after initialization propagate Q = q * dt.
/// Each `observe` is transactional across model, prediction, correction, recovery
/// and metadata. This small scalar adapter stages its work on a cloned filter.
/// It never reads a clock, changes the input units or infers a general state
/// vector from a measurement.
#[derive(Clone, Debug)]
pub struct ScalarSensorFilter {
    config: ScalarSensorConfig,
    inner: Option<KalmanFilter>,
    last_timestamp_s: Option<f64>,
    last_observation_timestamp_s: Option<f64>,
    last_accepted_update_timestamp_s: Option<f64>,
    last_incorporated_timestamp_s: Option<f64>,
    rejections_since_acceptance: u64,
    recovery_count: u64,
    candidate: Option<RejectedWindow>,
}

impl ScalarSensorFilter {
    pub fn new(config: ScalarSensorConfig) -> Result<Self, FilterError> {
        config.validate()?;
        Ok(Self {
            config,
            inner: None,
            last_timestamp_s: None,
            last_observation_timestamp_s: None,
            last_accepted_update_timestamp_s: None,
            last_incorporated_timestamp_s: None,
            rejections_since_acceptance: 0,
            recovery_count: 0,
            candidate: None,
        })
    }

    pub fn config(&self) -> &ScalarSensorConfig {
        &self.config
    }

    /// Process one timestamped reading. Event timestamps must be finite and
    /// strictly increasing. Use `None` for absence; NaN is not a sentinel.
    /// An error leaves all numerical state and all metadata unchanged.
    pub fn observe(
        &mut self,
        timestamp_s: f64,
        measurement: Option<f64>,
    ) -> Result<SensorEstimate, FilterError> {
        let dt = self.validate_event_time(timestamp_s)?;
        if measurement.is_some_and(|value| !value.is_finite()) {
            return Err(FilterError::NonFinite("measurement"));
        }
        let age_before = self.health_at(timestamp_s)?.estimate_age_s;
        let process_variance = if self.inner.is_some() {
            let q = self.config.process_variance_rate * dt;
            if !q.is_finite() {
                return Err(FilterError::Numerical("process variance q * dt overflowed"));
            }
            q
        } else {
            0.0
        };
        let mut next = self.clone();
        let result =
            next.observe_validated(timestamp_s, measurement, process_variance, age_before)?;
        *self = next;
        Ok(result)
    }

    /// Query health without advancing event time or changing filter state.
    /// The requested timestamp may equal or follow the last event, but cannot
    /// precede it. All timestamps use the caller's same origin and seconds.
    pub fn health_at(&self, timestamp_s: f64) -> Result<SensorHealth, FilterError> {
        finite_time(timestamp_s)?;
        if self.last_timestamp_s.is_some_and(|last| timestamp_s < last) {
            return Err(FilterError::InvalidParameter(
                "health timestamp cannot precede the last event",
            ));
        }
        let observation_age_s = age(timestamp_s, self.last_observation_timestamp_s)?;
        let accepted_update_age_s = age(timestamp_s, self.last_accepted_update_timestamp_s)?;
        let estimate_age_s = age(timestamp_s, self.last_incorporated_timestamp_s)?;
        let freshness = match estimate_age_s {
            None => SensorFreshness::Unobserved,
            Some(value) if value >= self.config.stale_after_s => SensorFreshness::Stale,
            Some(_) => SensorFreshness::Fresh,
        };
        Ok(SensorHealth {
            freshness,
            observation_age_s,
            accepted_update_age_s,
            estimate_age_s,
            rejections_since_acceptance: self.rejections_since_acceptance,
            recovery_count: self.recovery_count,
        })
    }

    fn validate_event_time(&self, timestamp_s: f64) -> Result<f64, FilterError> {
        finite_time(timestamp_s)?;
        let Some(last) = self.last_timestamp_s else {
            return Ok(0.0);
        };
        if timestamp_s <= last {
            return Err(FilterError::InvalidParameter(
                "event timestamps must be strictly increasing",
            ));
        }
        elapsed(timestamp_s, last)
    }

    fn observe_validated(
        &mut self,
        timestamp_s: f64,
        measurement: Option<f64>,
        process_variance: f64,
        age_before: Option<f64>,
    ) -> Result<SensorEstimate, FilterError> {
        let update_status;
        let mut mahalanobis_squared = None;
        let mut recovery_action = RecoveryAction::None;
        let mut recovery_reason = None;
        let mut recovery_rejections = 0;

        if let Some(filter) = self.inner.as_mut() {
            // Repeated intervals need no revalidation of an unchanged model.
            if filter.q()[(0, 0)] != process_variance {
                filter
                    .set_process_model(DMatrix::identity(1, 1), scalar_matrix(process_variance))?;
            }
            filter.predict(None, None, 1.0)?;
            let observation = measurement.map(|value| DVector::from_element(1, value));
            let outcome =
                filter.update_gated(observation.as_ref(), self.config.max_mahalanobis_squared)?;
            mahalanobis_squared = outcome
                .innovation
                .as_ref()
                .map(|value| value.mahalanobis_squared);
            match outcome.status {
                UpdateStatus::Accepted => {
                    update_status = SensorUpdateStatus::Accepted;
                    self.last_accepted_update_timestamp_s = Some(timestamp_s);
                    self.last_incorporated_timestamp_s = Some(timestamp_s);
                    self.rejections_since_acceptance = 0;
                    self.candidate = None;
                }
                UpdateStatus::Missing => {
                    update_status = SensorUpdateStatus::Missing;
                    self.candidate = None;
                }
                UpdateStatus::Rejected => {
                    update_status = SensorUpdateStatus::Rejected;
                    self.rejections_since_acceptance =
                        self.rejections_since_acceptance.checked_add(1).ok_or(
                            FilterError::Numerical("sensor rejection counter overflowed"),
                        )?;
                    // Rejected outcomes from the native kernel always have a
                    // finite present measurement and candidate innovation.
                    if let (Some(policy), Some(value), Some(innovation)) = (
                        self.config.recovery,
                        measurement,
                        outcome.innovation.as_ref(),
                    ) {
                        let confirmed = self.record_rejection(
                            timestamp_s,
                            value,
                            innovation.residual[0],
                            policy,
                        )?;
                        if let Some(count) = confirmed {
                            let new_count = self.recovery_count.checked_add(1).ok_or(
                                FilterError::Numerical("sensor recovery counter overflowed"),
                            )?;
                            self.inner.as_mut().expect("initialized filter").reset(
                                DVector::from_element(1, value),
                                scalar_matrix(self.config.measurement_variance),
                            )?;
                            self.last_incorporated_timestamp_s = Some(timestamp_s);
                            self.candidate = None;
                            self.recovery_count = new_count;
                            recovery_action = RecoveryAction::Reinitialized;
                            recovery_reason = Some(RecoveryReason::ConsistentRejections);
                            recovery_rejections = count;
                        }
                    }
                }
            }
        } else if let Some(value) = measurement {
            self.inner = Some(KalmanFilter::new(
                DVector::from_element(1, value),
                scalar_matrix(self.config.measurement_variance),
                DMatrix::identity(1, 1),
                scalar_matrix(0.0),
                DMatrix::identity(1, 1),
                scalar_matrix(self.config.measurement_variance),
            )?);
            self.last_incorporated_timestamp_s = Some(timestamp_s);
            update_status = SensorUpdateStatus::Initialized;
        } else {
            update_status = SensorUpdateStatus::Missing;
        }

        self.last_timestamp_s = Some(timestamp_s);
        if measurement.is_some() {
            self.last_observation_timestamp_s = Some(timestamp_s);
        }
        Ok(SensorEstimate {
            timestamp_s,
            measurement,
            estimate: self.inner.as_ref().map(|filter| filter.x()[0]),
            variance: self.inner.as_ref().map(|filter| filter.p()[(0, 0)]),
            update_status,
            mahalanobis_squared,
            recovery_action,
            recovery_reason,
            recovery_rejections,
            estimate_age_before_update_s: age_before,
            health: self.health_at(timestamp_s)?,
        })
    }

    fn record_rejection(
        &mut self,
        timestamp_s: f64,
        measurement: f64,
        residual: f64,
        policy: ReacquisitionPolicy,
    ) -> Result<Option<usize>, FilterError> {
        let sign = if residual > 0.0 {
            1
        } else if residual < 0.0 {
            -1
        } else {
            0
        };
        if sign == 0 {
            self.candidate = None;
            return Ok(None);
        }
        let window = match self.candidate {
            Some(previous) => {
                let gap = elapsed(timestamp_s, previous.last_timestamp_s)?;
                let minimum = previous.minimum.min(measurement);
                let maximum = previous.maximum.max(measurement);
                let span = maximum - minimum;
                if previous.residual_sign == sign
                    && gap <= policy.max_gap_s
                    && span.is_finite()
                    && span <= policy.max_measurement_span
                {
                    RejectedWindow {
                        last_timestamp_s: timestamp_s,
                        minimum,
                        maximum,
                        count: previous.count.checked_add(1).ok_or(FilterError::Numerical(
                            "recovery candidate counter overflowed",
                        ))?,
                        ..previous
                    }
                } else {
                    RejectedWindow::start(timestamp_s, measurement, sign)
                }
            }
            None => RejectedWindow::start(timestamp_s, measurement, sign),
        };
        let duration = elapsed(timestamp_s, window.first_timestamp_s)?;
        self.candidate = Some(window);
        Ok(
            (window.count >= policy.min_rejections && duration >= policy.min_duration_s)
                .then_some(window.count),
        )
    }
}

fn scalar_matrix(value: f64) -> DMatrix<f64> {
    DMatrix::from_element(1, 1, value)
}

fn finite_time(value: f64) -> Result<(), FilterError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(FilterError::NonFinite("timestamp_s"))
    }
}

fn elapsed(now: f64, before: f64) -> Result<f64, FilterError> {
    let value = now - before;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(FilterError::Numerical(
            "elapsed timestamp interval overflowed",
        ))
    }
}

fn age(now: f64, before: Option<f64>) -> Result<Option<f64>, FilterError> {
    before.map(|timestamp| elapsed(now, timestamp)).transpose()
}

fn positive(value: f64, message: &'static str) -> Result<(), FilterError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(FilterError::InvalidParameter(message))
    }
}

fn nonnegative(value: f64, message: &'static str) -> Result<(), FilterError> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(FilterError::InvalidParameter(message))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> ScalarSensorConfig {
        ScalarSensorConfig {
            process_variance_rate: 0.0,
            measurement_variance: 0.01,
            stale_after_s: 2.0,
            max_mahalanobis_squared: Some(9.0),
            recovery: None,
        }
    }

    fn recovering() -> ScalarSensorFilter {
        ScalarSensorFilter::new(ScalarSensorConfig {
            recovery: Some(ReacquisitionPolicy {
                min_rejections: 3,
                min_duration_s: 2.0,
                max_gap_s: 1.0,
                max_measurement_span: 0.2,
            }),
            ..config()
        })
        .unwrap()
    }

    fn assert_identical(actual: &ScalarSensorFilter, expected: &ScalarSensorFilter) {
        assert_eq!(actual.config, expected.config);
        assert_eq!(actual.last_timestamp_s, expected.last_timestamp_s);
        assert_eq!(
            actual.last_observation_timestamp_s,
            expected.last_observation_timestamp_s
        );
        assert_eq!(
            actual.last_accepted_update_timestamp_s,
            expected.last_accepted_update_timestamp_s
        );
        assert_eq!(
            actual.last_incorporated_timestamp_s,
            expected.last_incorporated_timestamp_s
        );
        assert_eq!(
            actual.rejections_since_acceptance,
            expected.rejections_since_acceptance
        );
        assert_eq!(actual.recovery_count, expected.recovery_count);
        assert_eq!(actual.candidate, expected.candidate);
        match (&actual.inner, &expected.inner) {
            (None, None) => {}
            (Some(a), Some(b)) => {
                assert_eq!(a.x(), b.x());
                assert_eq!(a.p(), b.p());
                assert_eq!(a.f(), b.f());
                assert_eq!(a.q(), b.q());
                assert_eq!(a.h(), b.h());
                assert_eq!(a.r(), b.r());
                assert_eq!(a.x_prior(), b.x_prior());
                assert_eq!(a.p_prior(), b.p_prior());
                assert_eq!(a.x_post(), b.x_post());
                assert_eq!(a.p_post(), b.p_post());
                assert_eq!(a.y(), b.y());
                assert_eq!(a.s(), b.s());
                assert_eq!(a.k(), b.k());
                assert_eq!(a.log_likelihood(), b.log_likelihood());
                assert_eq!(a.mahalanobis(), b.mahalanobis());
            }
            _ => panic!("initialization state changed"),
        }
    }

    #[test]
    fn configuration_rejects_nonfinite_and_invalid_limits() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
            assert!(ScalarSensorFilter::new(ScalarSensorConfig {
                process_variance_rate: value,
                ..config()
            })
            .is_err());
            assert!(ScalarSensorFilter::new(ScalarSensorConfig {
                max_mahalanobis_squared: Some(value),
                ..config()
            })
            .is_err());
        }
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, 0.0] {
            assert!(ScalarSensorFilter::new(ScalarSensorConfig {
                measurement_variance: value,
                ..config()
            })
            .is_err());
            assert!(ScalarSensorFilter::new(ScalarSensorConfig {
                stale_after_s: value,
                ..config()
            })
            .is_err());
            for field in 0..3 {
                let mut policy = recovering().config.recovery.unwrap();
                match field {
                    0 => policy.min_duration_s = value,
                    1 => policy.max_gap_s = value,
                    _ => policy.max_measurement_span = value,
                }
                assert!(ScalarSensorFilter::new(ScalarSensorConfig {
                    recovery: Some(policy),
                    ..config()
                })
                .is_err());
            }
        }
        for count in [0, 1] {
            let mut policy = recovering().config.recovery.unwrap();
            policy.min_rejections = count;
            assert!(ScalarSensorFilter::new(ScalarSensorConfig {
                recovery: Some(policy),
                ..config()
            })
            .is_err());
        }
        assert!(ScalarSensorFilter::new(ScalarSensorConfig {
            recovery: recovering().config.recovery,
            max_mahalanobis_squared: None,
            ..config()
        })
        .is_err());
        assert!(ScalarSensorFilter::new(ScalarSensorConfig {
            max_mahalanobis_squared: Some(0.0),
            ..config()
        })
        .is_ok());
    }

    #[test]
    fn missing_prefix_stays_unobserved_and_first_measurement_is_consumed_once() {
        let mut sensor = ScalarSensorFilter::new(config()).unwrap();
        for time in [10.0, 11.0] {
            let result = sensor.observe(time, None).unwrap();
            assert_eq!(result.update_status, SensorUpdateStatus::Missing);
            assert_eq!(result.estimate, None);
            assert_eq!(result.variance, None);
            assert_eq!(result.health.freshness, SensorFreshness::Unobserved);
            assert_eq!(result.health.estimate_age_s, None);
            assert_eq!(result.health.accepted_update_age_s, None);
        }
        let result = sensor.observe(12.0, Some(7.0)).unwrap();
        assert_eq!(result.update_status, SensorUpdateStatus::Initialized);
        assert_eq!(result.estimate, Some(7.0));
        assert_eq!(result.variance, Some(0.01));
        assert_eq!(result.mahalanobis_squared, None);
        assert_eq!(result.estimate_age_before_update_s, None);
        assert_eq!(result.health.estimate_age_s, Some(0.0));
        assert_eq!(result.health.accepted_update_age_s, None);
        let next = sensor.observe(13.0, Some(7.0)).unwrap();
        assert_eq!(next.update_status, SensorUpdateStatus::Accepted);
        assert!((next.variance.unwrap() - 0.005).abs() < 1e-15);
        assert_eq!(next.health.accepted_update_age_s, Some(0.0));
    }

    #[test]
    fn stale_boundary_is_inclusive_and_queries_never_advance_event_time() {
        let mut sensor = ScalarSensorFilter::new(config()).unwrap();
        sensor.observe(0.0, Some(0.0)).unwrap();
        let before = sensor.clone();
        assert_eq!(
            sensor.health_at(1.999).unwrap().freshness,
            SensorFreshness::Fresh
        );
        assert_eq!(
            sensor.health_at(2.0).unwrap().freshness,
            SensorFreshness::Stale
        );
        assert_eq!(sensor.health_at(100.0).unwrap().estimate_age_s, Some(100.0));
        assert_identical(&sensor, &before);
        assert!(sensor.health_at(-1.0).is_err());
        assert!(sensor.health_at(f64::NAN).is_err());
        assert_identical(&sensor, &before);
        assert_eq!(
            sensor.observe(1.0, Some(0.0)).unwrap().update_status,
            SensorUpdateStatus::Accepted
        );
    }

    #[test]
    fn isolated_spike_is_rejected_without_recovery_and_normal_reading_clears_history() {
        let mut sensor = recovering();
        sensor.observe(0.0, Some(0.0)).unwrap();
        let spike = sensor.observe(1.0, Some(10.0)).unwrap();
        assert_eq!(spike.update_status, SensorUpdateStatus::Rejected);
        assert_eq!(spike.estimate, Some(0.0));
        assert_eq!(spike.recovery_action, RecoveryAction::None);
        assert_eq!(spike.health.rejections_since_acceptance, 1);
        let normal = sensor.observe(2.0, Some(0.0)).unwrap();
        assert_eq!(normal.update_status, SensorUpdateStatus::Accepted);
        assert_eq!(normal.health.rejections_since_acceptance, 0);
        assert_eq!(normal.health.recovery_count, 0);
        for time in [3.0, 4.0] {
            assert_eq!(
                sensor.observe(time, Some(10.0)).unwrap().recovery_action,
                RecoveryAction::None
            );
        }
    }

    #[test]
    fn consistent_rejections_reinitialize_once_and_keep_original_rejection_evidence() {
        let mut sensor = recovering();
        sensor.observe(0.0, Some(0.0)).unwrap();
        sensor.observe(1.0, Some(0.0)).unwrap();
        for (time, value) in [(2.0, 10.0), (3.0, 10.05)] {
            assert_eq!(
                sensor.observe(time, Some(value)).unwrap().recovery_action,
                RecoveryAction::None
            );
        }
        let recovered = sensor.observe(4.0, Some(9.98)).unwrap();
        assert_eq!(recovered.update_status, SensorUpdateStatus::Rejected);
        assert!(recovered.mahalanobis_squared.unwrap() > 9.0);
        assert_eq!(recovered.recovery_action, RecoveryAction::Reinitialized);
        assert_eq!(
            recovered.recovery_reason,
            Some(RecoveryReason::ConsistentRejections)
        );
        assert_eq!(recovered.recovery_rejections, 3);
        assert_eq!(recovered.estimate, Some(9.98));
        assert_eq!(recovered.variance, Some(0.01));
        assert_eq!(recovered.estimate_age_before_update_s, Some(3.0));
        assert_eq!(recovered.health.accepted_update_age_s, Some(3.0));
        assert_eq!(recovered.health.estimate_age_s, Some(0.0));
        assert_eq!(recovered.health.rejections_since_acceptance, 3);
        assert_eq!(recovered.health.recovery_count, 1);
        let next = sensor.observe(5.0, Some(9.98)).unwrap();
        assert!((next.variance.unwrap() - 0.005).abs() < 1e-15);
        assert_eq!(next.update_status, SensorUpdateStatus::Accepted);
        assert_eq!(next.recovery_action, RecoveryAction::None);
        assert_eq!(next.recovery_rejections, 0);
        assert_eq!(next.health.accepted_update_age_s, Some(0.0));
        assert_eq!(next.health.rejections_since_acceptance, 0);
        assert_eq!(next.health.recovery_count, 1);
    }

    #[test]
    fn recovery_is_disabled_unless_configured() {
        let mut sensor = ScalarSensorFilter::new(config()).unwrap();
        sensor.observe(0.0, Some(0.0)).unwrap();
        for time in 1..=20 {
            let result = sensor.observe(f64::from(time), Some(10.0)).unwrap();
            assert_eq!(result.update_status, SensorUpdateStatus::Rejected);
            assert_eq!(result.recovery_action, RecoveryAction::None);
            assert_eq!(result.estimate, Some(0.0));
        }
        assert_eq!(sensor.health_at(20.0).unwrap().recovery_count, 0);
        assert_eq!(
            sensor.health_at(20.0).unwrap().freshness,
            SensorFreshness::Stale
        );
    }

    #[test]
    fn recovery_requires_both_count_and_elapsed_duration() {
        let mut configuration = recovering().config;
        configuration.recovery.as_mut().unwrap().max_gap_s = 1.5;
        let mut sensor = ScalarSensorFilter::new(configuration).unwrap();
        sensor.observe(0.0, Some(0.0)).unwrap();
        for time in [1.0, 1.5, 2.0] {
            assert_eq!(
                sensor.observe(time, Some(10.0)).unwrap().recovery_action,
                RecoveryAction::None
            );
        }
        let result = sensor.observe(3.0, Some(10.0)).unwrap();
        assert_eq!(result.recovery_action, RecoveryAction::Reinitialized);
        assert_eq!(result.recovery_rejections, 4);
    }

    #[test]
    fn missing_breaks_confirmation_but_preserves_rejection_history() {
        let mut sensor = recovering();
        sensor.observe(0.0, Some(0.0)).unwrap();
        sensor.observe(1.0, Some(10.0)).unwrap();
        sensor.observe(2.0, Some(10.0)).unwrap();
        let missing = sensor.observe(3.0, None).unwrap();
        assert_eq!(missing.update_status, SensorUpdateStatus::Missing);
        assert_eq!(missing.health.rejections_since_acceptance, 2);
        assert_eq!(missing.health.observation_age_s, Some(1.0));
        assert_eq!(missing.health.estimate_age_s, Some(3.0));
        for time in [4.0, 5.0] {
            assert_eq!(
                sensor.observe(time, Some(10.0)).unwrap().recovery_action,
                RecoveryAction::None
            );
        }
        let result = sensor.observe(6.0, Some(10.0)).unwrap();
        assert_eq!(result.recovery_rejections, 3);
        assert_eq!(result.health.rejections_since_acceptance, 5);
    }

    #[test]
    fn excessive_event_gap_restarts_confirmation() {
        let mut sensor = recovering();
        sensor.observe(0.0, Some(0.0)).unwrap();
        for time in [1.0, 2.0, 4.0, 5.0] {
            assert_eq!(
                sensor.observe(time, Some(10.0)).unwrap().recovery_action,
                RecoveryAction::None
            );
        }
        let result = sensor.observe(6.0, Some(10.0)).unwrap();
        assert_eq!(result.recovery_rejections, 3);
        assert_eq!(result.health.rejections_since_acceptance, 5);
    }

    #[test]
    fn residual_direction_change_restarts_confirmation() {
        let mut sensor = recovering();
        sensor.observe(0.0, Some(0.0)).unwrap();
        for (time, value) in [(1.0, 10.0), (2.0, -10.0), (3.0, -10.0)] {
            assert_eq!(
                sensor.observe(time, Some(value)).unwrap().recovery_action,
                RecoveryAction::None
            );
        }
        let result = sensor.observe(4.0, Some(-10.0)).unwrap();
        assert_eq!(result.recovery_rejections, 3);
        assert_eq!(result.estimate, Some(-10.0));
    }

    #[test]
    fn whole_window_span_not_just_adjacent_differences_must_be_bounded() {
        let mut sensor = recovering();
        sensor.observe(0.0, Some(0.0)).unwrap();
        for (time, value) in [(1.0, 10.0), (2.0, 10.15), (3.0, 10.30), (4.0, 10.31)] {
            assert_eq!(
                sensor.observe(time, Some(value)).unwrap().recovery_action,
                RecoveryAction::None
            );
        }
        let result = sensor.observe(5.0, Some(10.29)).unwrap();
        assert_eq!(result.recovery_rejections, 3);
        assert_eq!(result.estimate, Some(10.29));
    }

    #[test]
    fn missing_prediction_increases_variance_and_distinguishes_all_ages() {
        let mut sensor = ScalarSensorFilter::new(ScalarSensorConfig {
            process_variance_rate: 0.1,
            ..config()
        })
        .unwrap();
        sensor.observe(0.0, Some(0.0)).unwrap();
        let accepted = sensor.observe(1.0, Some(0.0)).unwrap();
        sensor.observe(2.0, Some(10.0)).unwrap();
        let missing = sensor.observe(3.0, None).unwrap();
        assert!((missing.variance.unwrap() - accepted.variance.unwrap() - 0.2).abs() < 1e-14);
        assert_eq!(missing.estimate, Some(0.0));
        assert_eq!(missing.health.observation_age_s, Some(1.0));
        assert_eq!(missing.health.accepted_update_age_s, Some(2.0));
        assert_eq!(missing.health.estimate_age_s, Some(2.0));
        assert_eq!(missing.health.freshness, SensorFreshness::Stale);
        assert_eq!(missing.health.rejections_since_acceptance, 1);
    }

    #[test]
    fn invalid_inputs_do_not_mutate_numerical_state_or_confirmation_history() {
        let mut sensor = recovering();
        sensor.observe(0.0, Some(0.0)).unwrap();
        sensor.observe(1.0, Some(10.0)).unwrap();
        let before = sensor.clone();
        for (time, value) in [
            (1.0, Some(10.0)),
            (0.0, Some(10.0)),
            (f64::NAN, Some(10.0)),
            (f64::INFINITY, None),
            (2.0, Some(f64::NAN)),
            (2.0, Some(f64::INFINITY)),
        ] {
            assert!(sensor.observe(time, value).is_err());
            assert_identical(&sensor, &before);
        }
        sensor.observe(2.0, Some(10.0)).unwrap();
        assert_eq!(
            sensor.observe(3.0, Some(10.0)).unwrap().recovery_rejections,
            3
        );
    }

    #[test]
    fn numerical_update_failure_rolls_back_prediction_and_all_timestamps() {
        let mut sensor = ScalarSensorFilter::new(ScalarSensorConfig {
            process_variance_rate: 0.1,
            ..config()
        })
        .unwrap();
        sensor.observe(0.0, Some(0.0)).unwrap();
        let before = sensor.clone();
        assert!(sensor.observe(1.0, Some(f64::MAX)).is_err());
        assert_identical(&sensor, &before);
        let mut reference = before;
        assert_eq!(
            sensor.observe(1.0, Some(0.1)).unwrap(),
            reference.observe(1.0, Some(0.1)).unwrap()
        );
    }

    #[test]
    fn process_variance_overflow_on_missing_input_is_atomic() {
        let mut sensor = ScalarSensorFilter::new(ScalarSensorConfig {
            process_variance_rate: 1e308,
            ..config()
        })
        .unwrap();
        sensor.observe(0.0, Some(0.0)).unwrap();
        let before = sensor.clone();
        assert!(sensor.observe(10.0, None).is_err());
        assert_identical(&sensor, &before);
        let result = sensor.observe(0.5, None).unwrap();
        assert!(result.variance.unwrap().is_finite());
        assert_eq!(result.update_status, SensorUpdateStatus::Missing);
    }

    #[test]
    fn timestamp_interval_and_accumulated_age_overflow_are_atomic() {
        let mut unobserved = ScalarSensorFilter::new(config()).unwrap();
        unobserved.observe(-1e308, None).unwrap();
        let before = unobserved.clone();
        assert!(unobserved.observe(1e308, None).is_err());
        assert_identical(&unobserved, &before);

        let mut sensor = ScalarSensorFilter::new(config()).unwrap();
        sensor.observe(-1e308, Some(0.0)).unwrap();
        sensor.observe(0.0, None).unwrap();
        let before = sensor.clone();
        // Each adjacent interval is finite; age since the incorporated reading
        // would overflow. A new accepted measurement must not hide that error.
        assert!(sensor.observe(1e308, Some(0.0)).is_err());
        assert!(sensor.health_at(1e308).is_err());
        assert_identical(&sensor, &before);
    }

    #[test]
    fn irregular_ungated_replay_matches_the_existing_native_equations() {
        let configuration = ScalarSensorConfig {
            process_variance_rate: 0.12,
            measurement_variance: 0.3,
            max_mahalanobis_squared: None,
            ..config()
        };
        let mut sensor = ScalarSensorFilter::new(configuration).unwrap();
        let initialized = sensor.observe(2.0, Some(4.0)).unwrap();
        assert_eq!(initialized.variance, Some(0.3));
        let mut reference = KalmanFilter::new(
            DVector::from_element(1, 4.0),
            scalar_matrix(0.3),
            DMatrix::identity(1, 1),
            scalar_matrix(0.0),
            DMatrix::identity(1, 1),
            scalar_matrix(0.3),
        )
        .unwrap();
        let mut previous = 2.0;
        for (time, value) in [
            (2.2, Some(4.1)),
            (2.7, None),
            (4.3, Some(5.0)),
            (4.4, Some(-1.0)),
        ] {
            reference
                .set_process_model(
                    DMatrix::identity(1, 1),
                    scalar_matrix(0.12 * (time - previous)),
                )
                .unwrap();
            reference.predict(None, None, 1.0).unwrap();
            reference
                .update(value.map(|v| DVector::from_element(1, v)).as_ref())
                .unwrap();
            let actual = sensor.observe(time, value).unwrap();
            assert_eq!(actual.estimate, Some(reference.x()[0]));
            assert_eq!(actual.variance, Some(reference.p()[(0, 0)]));
            assert_eq!(actual.recovery_action, RecoveryAction::None);
            previous = time;
        }
    }
}

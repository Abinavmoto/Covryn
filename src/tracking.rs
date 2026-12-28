//! Timestamped, class-aware tracking of externally supplied detections.
//!
//! Each track has state `[cx, vx, cy, vy, width, height]`. Association uses a
//! four-dimensional innovation gate and global minimum-cost assignment. The
//! default assignment first maximizes the number of valid matches, then minimizes
//! their total ranking cost. The default cost is normalized innovation squared
//! (NIS); optional Gaussian likelihood also accounts for innovation uncertainty.
//! Two-stage video tracking can instead maximize overlap above a floor.
//! The NIS gate applies to all modes. The default mode treats
//! detector confidence as metadata. An opt-in two-stage mode uses confidence
//! to prioritize association and suppress weak births, with bounded lost-track
//! reactivation. Confidence is never converted into measurement covariance.
//!
//! Motion-only by default. Optional RGB observations can disambiguate some
//! crossings. Similar appearances and long occlusions can still change
//! identities. It uses bounded, heap-allocated storage and makes no hard
//! real-time or allocation-free guarantee.

use crate::kalman::ensure_finite_matrix;
use crate::{q_continuous_white_noise, FilterError, KalmanFilter};
use nalgebra::{DMatrix, DVector};
use std::error::Error;
use std::fmt;

/// Hard limits bound the association matrix and track storage. Configure lower
/// limits for a smaller working set; storage grows with active tracks.
pub const MAX_TRACKER_CAPACITY: usize = 1024;

/// Cost used to rank associations that already pass the class and NIS gates.
///
/// Both policies first maximize the number of valid matches. The default
/// preserves the original squared Mahalanobis cost. Gaussian likelihood adds
/// the innovation covariance's log determinant to account for the volume of
/// uncertainty as well as the normalized residual.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AssociationMetric {
    #[default]
    Mahalanobis,
    /// Minimize `NIS + ln(det(S))`, where `S` is innovation covariance.
    /// The common Gaussian constant and positive factor 1/2 are omitted.
    GaussianLikelihood,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundingBox {
    pub x_min: f64,
    pub y_min: f64,
    pub x_max: f64,
    pub y_max: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Detection {
    pub bbox: BoundingBox,
    /// Finite confidence in [0, 1]. Thresholds apply only in two-stage mode.
    pub confidence: f64,
    pub class_id: Option<u32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TrackerConfig {
    pub max_tracks: usize,
    pub max_detections: usize,
    /// Hide from active output when time since the last matched detection is
    /// strictly greater than this duration. The default single-stage tracker
    /// expires the track; two-stage mode may retain confirmed tracks as lost.
    /// Zero prevents active persistence across positive gaps.
    pub max_age_s: f64,
    /// Total observations, including birth, required for confirmation.
    pub min_hits: usize,
    pub max_mahalanobis_squared: f64,
    /// Center acceleration noise intensity, in coordinate units squared / s^3.
    pub acceleration_spectral_density: f64,
    /// Width/height random-walk intensity, in coordinate units squared / s.
    pub size_spectral_density: f64,
    /// Positive diagonal variance for observations [cx, cy, width, height].
    pub measurement_variance: f64,
    /// Initial center velocity variance, in coordinate units squared / s^2.
    pub initial_velocity_variance: f64,
}

impl Default for TrackerConfig {
    fn default() -> Self {
        Self {
            max_tracks: 256,
            max_detections: 256,
            max_age_s: 1.0,
            min_hits: 2,
            max_mahalanobis_squared: 16.0,
            acceleration_spectral_density: 25.0,
            size_spectral_density: 4.0,
            measurement_variance: 4.0,
            initial_velocity_variance: 100.0,
        }
    }
}

impl TrackerConfig {
    fn validate(&self) -> Result<(), TrackingError> {
        if !(1..=MAX_TRACKER_CAPACITY).contains(&self.max_tracks) {
            return Err(TrackingError::InvalidConfig(
                "max_tracks must be in 1..=1024",
            ));
        }
        if !(1..=MAX_TRACKER_CAPACITY).contains(&self.max_detections) {
            return Err(TrackingError::InvalidConfig(
                "max_detections must be in 1..=1024",
            ));
        }
        if self.min_hits == 0 {
            return Err(TrackingError::InvalidConfig("min_hits must be positive"));
        }
        for (name, value) in [
            ("max_age_s", self.max_age_s),
            ("max_mahalanobis_squared", self.max_mahalanobis_squared),
            (
                "acceleration_spectral_density",
                self.acceleration_spectral_density,
            ),
            ("size_spectral_density", self.size_spectral_density),
            ("initial_velocity_variance", self.initial_velocity_variance),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(TrackingError::InvalidConfig(name));
            }
        }
        if !self.measurement_variance.is_finite() || self.measurement_variance <= 0.0 {
            return Err(TrackingError::InvalidConfig(
                "measurement_variance must be finite and positive",
            ));
        }
        Ok(())
    }
}

/// Optional confidence association and lost-track retention rules.
///
/// This is separate from `TrackerConfig` so existing struct literals and the
/// default single-stage tracker keep their original behavior. Scores in
/// `[low, high)` can update only unmatched, confirmed active tracks. Scores
/// `>= high` participate in the first stage; only unmatched scores `>= new`
/// create tracks. Confirmed tracks may be hidden after `max_age_s` and retained
/// until `max_lost_age_s`, measured from their last observation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoStageConfig {
    pub low_confidence_threshold: f64,
    pub high_confidence_threshold: f64,
    pub new_track_threshold: f64,
    pub max_lost_age_s: f64,
    /// Additional IoU gate between a lost track's predicted box and a high-
    /// confidence detection. Class compatibility and NIS gating still apply.
    pub min_reactivation_iou: f64,
}

impl Default for TwoStageConfig {
    fn default() -> Self {
        Self {
            low_confidence_threshold: 0.1,
            high_confidence_threshold: 0.6,
            new_track_threshold: 0.7,
            max_lost_age_s: 3.0,
            min_reactivation_iou: 0.1,
        }
    }
}

impl TwoStageConfig {
    fn validate(&self, config: &TrackerConfig) -> Result<(), TrackingError> {
        if [
            self.low_confidence_threshold,
            self.high_confidence_threshold,
            self.new_track_threshold,
            self.min_reactivation_iou,
        ]
        .iter()
        .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
        {
            return Err(TrackingError::InvalidConfig(
                "confidence thresholds and min_reactivation_iou must be finite in [0, 1]",
            ));
        }
        if self.low_confidence_threshold > self.high_confidence_threshold
            || self.high_confidence_threshold > self.new_track_threshold
        {
            return Err(TrackingError::InvalidConfig(
                "thresholds must satisfy low <= high <= new_track",
            ));
        }
        if !self.max_lost_age_s.is_finite() || self.max_lost_age_s < config.max_age_s {
            return Err(TrackingError::InvalidConfig(
                "max_lost_age_s must be finite and at least max_age_s",
            ));
        }
        Ok(())
    }
}

/// Optional overlap assignment for detections in consecutive video frames.
///
/// Each confidence pass maximizes summed positive overlap above its floor.
/// The high pass can multiply IoU by detector confidence before applying the
/// floor. The low pass always uses unweighted IoU. A floor of 1 disables
/// matches in that pass. The class, NIS and lost-track IoU gates still apply.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OverlapConfig {
    pub high_min_iou: f64,
    pub low_min_iou: f64,
    pub weight_by_confidence: bool,
}

impl Default for OverlapConfig {
    fn default() -> Self {
        Self {
            high_min_iou: 0.2,
            low_min_iou: 0.5,
            weight_by_confidence: true,
        }
    }
}

/// An owned account of the last successful frame's association decisions.
///
/// Queries do not change the tracker. A failed frame preserves the previous
/// diagnostics. Low-score detections never create tracks in two-stage mode;
/// `suppressed_births` includes unmatched detections below the birth threshold.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AssociationDiagnostics {
    pub single_stage_matches: usize,
    pub high_confidence_matches: usize,
    pub low_confidence_matches: usize,
    pub ignored_detections: usize,
    pub suppressed_births: usize,
    pub new_track_ids: Vec<u64>,
    pub reactivated_track_ids: Vec<u64>,
    pub lost_track_ids: Vec<u64>,
    pub expired_track_ids: Vec<u64>,
}

/// How an original detection row was consumed in the last successful frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssociationStage {
    Birth,
    SingleStage,
    HighConfidence,
    LowConfidence,
    Reactivation,
}

/// Exact input-row provenance for one observed track, including new births.
///
/// The index addresses the original input before confidence filtering. There
/// is no record for an ignored/suppressed detection or an unobserved prediction.
/// This is an association decision, not verified physical identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DetectionAssociation {
    pub detection_index: usize,
    pub track_id: u64,
    pub stage: AssociationStage,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TrackedObject {
    pub id: u64,
    pub bbox: BoundingBox,
    pub class_id: Option<u32>,
    /// Confidence of the last associated detection; retained on predictions.
    pub confidence: f64,
    pub last_seen_s: f64,
    /// Time since birth. Time since observation is timestamp_s - last_seen_s.
    pub age_s: f64,
    /// Total associated observations, including the detection that created it.
    pub hits: usize,
    pub confirmed: bool,
    /// True for a matched detection or birth in the current frame.
    pub observed: bool,
    pub velocity_x: f64,
    pub velocity_y: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum TrackingError {
    InvalidConfig(&'static str),
    InvalidInput(&'static str),
    CapacityExceeded {
        kind: &'static str,
        limit: usize,
        requested: usize,
    },
    IdExhausted,
    CounterOverflow(&'static str),
    Numerical(FilterError),
}

impl fmt::Display for TrackingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(message) => write!(f, "invalid tracker configuration: {message}"),
            Self::InvalidInput(message) => write!(f, "invalid tracking input: {message}"),
            Self::CapacityExceeded {
                kind,
                limit,
                requested,
            } => write!(
                f,
                "{kind} capacity {limit} exceeded by requested count {requested}"
            ),
            Self::IdExhausted => f.write_str("track ID space exhausted"),
            Self::CounterOverflow(name) => write!(f, "{name} overflowed"),
            Self::Numerical(error) => write!(f, "tracking numerical error: {error}"),
        }
    }
}

impl Error for TrackingError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Numerical(error) => Some(error),
            _ => None,
        }
    }
}

impl From<FilterError> for TrackingError {
    fn from(error: FilterError) -> Self {
        Self::Numerical(error)
    }
}

#[derive(Clone, Debug)]
struct Track {
    id: u64,
    filter: KalmanFilter,
    // Unfiltered detection, never advanced by a missing frame.
    last_box: BoundingBox,
    color: Option<[f64; 3]>,
    class_id: Option<u32>,
    confidence: f64,
    created_s: f64,
    last_seen_s: f64,
    hits: usize,
    observed: bool,
}

// Keep one running RGB estimate per track. Never retain source pixels.
type Colors<'a> = Option<&'a [Option<[u8; 3]>]>;

impl Track {
    fn observe_color(&mut self, rgb: [u8; 3]) {
        let color = rgb.map(f64::from);
        self.color = Some(match self.color {
            None => color,
            Some(old) => std::array::from_fn(|i| old[i] + 0.2 * (color[i] - old[i])),
        });
    }

    fn color_cost(&self, colors: Colors<'_>, index: usize) -> f64 {
        let (Some(old), Some(rgb)) = (self.color, colors.and_then(|c| c[index])) else {
            return 0.0;
        };
        let distance: f64 = old
            .iter()
            .zip(rgb)
            .map(|(a, b)| (a - f64::from(b)).powi(2))
            .sum();
        4.0 * (distance / 255.0_f64.powi(2)).min(1.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum VideoPolicy {
    ActiveFirst,
    ObservationRecovery,
    SharedMotion { fps: f64 },
    Dense { frame_s: f64 },
}

/// A bounded tracker accepting strictly increasing timestamps in seconds.
///
/// Every successful update returns all active tracks in ID order, including
/// tentative tracks and unmatched predictions. A whole frame is transactional:
/// an error preserves states, IDs, expiry decisions and the previous timestamp.
#[derive(Clone, Debug)]
pub struct MultiObjectTracker {
    config: TrackerConfig,
    two_stage: Option<TwoStageConfig>,
    overlap: Option<OverlapConfig>,
    video_policy: VideoPolicy,
    association_metric: AssociationMetric,
    tracks: Vec<Track>,
    last_timestamp_s: Option<f64>,
    next_id: u64,
    diagnostics: AssociationDiagnostics,
    associations: Vec<DetectionAssociation>,
}

impl MultiObjectTracker {
    pub fn new(config: TrackerConfig) -> Result<Self, TrackingError> {
        Self::with_association_metric(config, AssociationMetric::Mahalanobis)
    }

    /// Choose a ranking cost without changing the NIS gate or lifecycle.
    pub fn with_association_metric(
        config: TrackerConfig,
        association_metric: AssociationMetric,
    ) -> Result<Self, TrackingError> {
        config.validate()?;
        Ok(Self {
            config,
            two_stage: None,
            overlap: None,
            video_policy: VideoPolicy::ActiveFirst,
            association_metric,
            tracks: Vec::new(),
            last_timestamp_s: None,
            next_id: 1,
            diagnostics: AssociationDiagnostics::default(),
            associations: Vec::new(),
        })
    }

    /// Enable explicit confidence matching and bounded lost-track retention.
    /// Active tracks get first choice of high-confidence detections; remaining
    /// high detections may reactivate retained confirmed tracks. The second
    /// confidence stage uses low detections only for unmatched confirmed active
    /// tracks. This motion-only rule is not appearance re-identification.
    pub fn with_two_stage(
        config: TrackerConfig,
        two_stage: TwoStageConfig,
    ) -> Result<Self, TrackingError> {
        Self::with_two_stage_and_association_metric(
            config,
            two_stage,
            AssociationMetric::Mahalanobis,
        )
    }

    /// Combine confidence/lifecycle rules with an explicit ranking cost.
    pub fn with_two_stage_and_association_metric(
        config: TrackerConfig,
        two_stage: TwoStageConfig,
        association_metric: AssociationMetric,
    ) -> Result<Self, TrackingError> {
        let mut tracker = Self::with_association_metric(config, association_metric)?;
        two_stage.validate(&tracker.config)?;
        tracker.two_stage = Some(two_stage);
        Ok(tracker)
    }

    /// Track scored boxes in source pixels at a regular processed frame rate.
    ///
    /// The preset expects nearby sightings to overlap the predicted box. Use
    /// source timestamps for updates. FPS controls how long an ID stays active
    /// before it needs a high-confidence match to return. A confirmed track
    /// may return after a gap of up to 1.5 seconds at ordinary video rates.
    pub fn for_video(width: u32, height: u32, fps: f64) -> Result<Self, TrackingError> {
        let (config, stage) = Self::video_config(width, height, fps)?;
        Self::with_overlap(config, stage, OverlapConfig::default())
    }

    /// Estimate a common image translation from scored detections.
    ///
    /// At least three confirmed tracks seen in the previous update must
    /// match strong detections provisionally. The median center offset
    /// shifts all predictions before the final assignment. Velocities are
    /// relative to this shared motion. A group moving together can produce
    /// the same signal as camera motion.
    pub fn for_shared_motion_video(
        width: u32,
        height: u32,
        fps: f64,
    ) -> Result<Self, TrackingError> {
        let (mut config, mut stage) = Self::video_config(width, height, fps)?;
        // Calibrate residual motion per processed frame after removing the
        // common translation. Convert back to seconds for irregular updates.
        let r = config.measurement_variance;
        config.initial_velocity_variance = r * fps.powi(2);
        config.acceleration_spectral_density = 0.002 * r * fps.powi(3);
        config.size_spectral_density = 0.5 * r * fps;
        stage.new_track_threshold = stage.high_confidence_threshold;
        stage.min_reactivation_iou = 0.15;
        let overlap = OverlapConfig {
            high_min_iou: stage.min_reactivation_iou,
            ..OverlapConfig::default()
        };
        let mut tracker = Self::with_overlap(config, stage, overlap)?;
        tracker.video_policy = VideoPolicy::SharedMotion { fps };
        Ok(tracker)
    }

    /// Track a stream of candidate boxes without using detector confidence.
    ///
    /// Use only when the caller has already selected the candidates or when
    /// the supplied scores have no usable ranking. Even a zero can start or
    /// reactivate a track. Input confidence is still validated and reported.
    pub fn for_unscored_video(width: u32, height: u32, fps: f64) -> Result<Self, TrackingError> {
        let (config, stage) = Self::video_config(width, height, fps)?;
        Self::with_overlap(
            config,
            TwoStageConfig {
                low_confidence_threshold: 0.0,
                high_confidence_threshold: 0.0,
                new_track_threshold: 0.0,
                ..stage
            },
            OverlapConfig {
                weight_by_confidence: false,
                ..OverlapConfig::default()
            },
        )
    }

    /// Jointly match active and retained IDs in crowded, equal-weight video.
    ///
    /// Use for preselected candidates with smooth motion and frequent brief
    /// gaps. Scores remain metadata, even for births. A strong prediction may
    /// reclaim an observation from a weaker active neighbor. Abrupt turns or
    /// unrelated objects entering the same space can still cause ID switches.
    pub fn for_dense_video(width: u32, height: u32, fps: f64) -> Result<Self, TrackingError> {
        let (mut config, _) = Self::video_config(width, height, fps)?;
        // Smooth velocity independently of short-term center jitter. Express
        // noise in source units relative to the observation variance.
        let r = config.measurement_variance;
        config.initial_velocity_variance = 62.5 * r;
        config.acceleration_spectral_density = 1.5625 * r;
        config.size_spectral_density = 2.5 * r;
        config.max_tracks = 512;
        let stage = TwoStageConfig {
            low_confidence_threshold: 0.0,
            high_confidence_threshold: 0.0,
            new_track_threshold: 0.0,
            max_lost_age_s: config.max_age_s.max(2.5),
            min_reactivation_iou: 0.1,
        };
        let overlap = OverlapConfig {
            high_min_iou: stage.min_reactivation_iou,
            low_min_iou: stage.min_reactivation_iou,
            weight_by_confidence: false,
        };
        let mut tracker = Self::with_overlap(config, stage, overlap)?;
        tracker.video_policy = VideoPolicy::Dense { frame_s: 1.0 / fps };
        Ok(tracker)
    }

    fn video_config(
        width: u32,
        height: u32,
        fps: f64,
    ) -> Result<(TrackerConfig, TwoStageConfig), TrackingError> {
        if width == 0 || height == 0 || !fps.is_finite() || fps <= 0.0 {
            return Err(TrackingError::InvalidConfig(
                "positive video dimensions and finite positive fps required",
            ));
        }
        // Map variances from the replay's 416-pixel reference to source units.
        let variance_scale = (f64::from(width.max(height)) / 416.0).powi(2);
        let max_age_s = 1.5 / fps;
        let config = TrackerConfig {
            max_age_s,
            min_hits: 2,
            measurement_variance: 4.0 * variance_scale,
            initial_velocity_variance: 40_000.0 * variance_scale,
            acceleration_spectral_density: 900.0 * variance_scale,
            size_spectral_density: 100.0 * variance_scale,
            // This loose outlier guard is paired with mandatory overlap.
            // A tighter gate discards fast, overlapping large boxes.
            max_mahalanobis_squared: 400.0,
            ..TrackerConfig::default()
        };
        let stage = TwoStageConfig {
            low_confidence_threshold: 0.1,
            high_confidence_threshold: 0.5,
            new_track_threshold: 0.6,
            max_lost_age_s: max_age_s.max(1.5),
            min_reactivation_iou: 0.2,
        };
        Ok((config, stage))
    }

    /// Opt into overlap assignment instead of cardinality-first NIS ranking.
    /// Use only where a true match is expected to overlap the prediction.
    pub fn with_overlap(
        config: TrackerConfig,
        two_stage: TwoStageConfig,
        overlap: OverlapConfig,
    ) -> Result<Self, TrackingError> {
        for floor in [overlap.high_min_iou, overlap.low_min_iou] {
            if !(0.0..=1.0).contains(&floor) {
                return Err(TrackingError::InvalidConfig(
                    "overlap floors must be finite and in [0, 1]",
                ));
            }
        }
        let mut tracker = Self::with_two_stage(config, two_stage)?;
        tracker.overlap = Some(overlap);
        Ok(tracker)
    }

    /// Give a retained ID a second chance if a moving object stopped or
    /// reversed while hidden. If the prediction fails the reactivation IoU
    /// gate within one second of the last detection, require at least 0.60
    /// IoU with that observation. Use half the observed IoU for the usual
    /// overlap floors and ranking. Class, score, motion and color checks
    /// still apply.
    ///
    /// This can give an old ID to a new object arriving at the same place.
    /// Only available with overlap matching. The retention time is unchanged.
    pub fn with_observation_recovery(mut self) -> Result<Self, TrackingError> {
        if self.overlap.is_none() {
            return Err(TrackingError::InvalidConfig(
                "observation recovery requires overlap matching",
            ));
        }
        if matches!(
            self.video_policy,
            VideoPolicy::Dense { .. } | VideoPolicy::SharedMotion { .. }
        ) {
            return Err(TrackingError::InvalidConfig(
                "dense and shared-motion profiles cannot use observation recovery",
            ));
        }
        self.video_policy = VideoPolicy::ObservationRecovery;
        Ok(self)
    }

    /// Maximum number of detection rows accepted per frame.
    pub fn max_detections(&self) -> usize {
        self.config.max_detections
    }

    pub fn overlap_config(&self) -> Option<&OverlapConfig> {
        self.overlap.as_ref()
    }

    /// The innovation metric. When overlap_config() is present, Mahalanobis
    /// distance is used only for gating and overlap determines assignment.
    pub fn association_metric(&self) -> AssociationMetric {
        self.association_metric
    }

    pub fn two_stage_config(&self) -> Option<&TwoStageConfig> {
        self.two_stage.as_ref()
    }

    /// Current lifecycle, capacity and noise settings.
    pub fn config(&self) -> &TrackerConfig {
        &self.config
    }

    /// Replace lifecycle, noise and optional matching settings.
    ///
    /// Association metric and video policy are preserved. Tracks, IDs and the
    /// last timestamp are cleared. Overlap matching still requires two-stage
    /// confidence rules. Dense and shared-motion policies still require overlap.
    pub fn reconfigure(
        &mut self,
        config: TrackerConfig,
        two_stage: Option<TwoStageConfig>,
        overlap: Option<OverlapConfig>,
    ) -> Result<(), TrackingError> {
        config.validate()?;
        if let Some(stage) = two_stage {
            stage.validate(&config)?;
        } else if overlap.is_some() {
            return Err(TrackingError::InvalidConfig(
                "overlap matching requires two-stage confidence rules",
            ));
        }
        if let Some(overlap) = overlap {
            for floor in [overlap.high_min_iou, overlap.low_min_iou] {
                if !(0.0..=1.0).contains(&floor) {
                    return Err(TrackingError::InvalidConfig(
                        "overlap floors must be finite and in [0, 1]",
                    ));
                }
            }
        } else if matches!(
            self.video_policy,
            VideoPolicy::Dense { .. }
                | VideoPolicy::SharedMotion { .. }
                | VideoPolicy::ObservationRecovery
        ) {
            return Err(TrackingError::InvalidConfig(
                "this video policy requires overlap matching",
            ));
        }
        self.config = config;
        self.two_stage = two_stage;
        self.overlap = overlap;
        self.reset();
        Ok(())
    }

    pub fn diagnostics(&self) -> &AssociationDiagnostics {
        &self.diagnostics
    }

    /// Last successful frame's consumed detections, ordered by original index.
    /// Failed frames preserve this snapshot. Successful empty frames and reset
    /// clear it. Querying never advances time or changes tracker state.
    pub fn associations(&self) -> &[DetectionAssociation] {
        &self.associations
    }

    /// Snapshots of retained confirmed tracks hidden from normal output.
    /// These use the most recent successful event timestamp and never read a
    /// clock or predict again. Active and lost tracks share `max_tracks`.
    pub fn lost_tracks(&self) -> Result<Vec<TrackedObject>, TrackingError> {
        let Some(timestamp_s) = self.last_timestamp_s else {
            return Ok(Vec::new());
        };
        self.tracks
            .iter()
            .filter(|track| timestamp_s - track.last_seen_s > self.config.max_age_s)
            .map(|track| tracked_object(track, timestamp_s, &self.config))
            .collect()
    }

    /// Clear all tracks and the timestamp, restarting IDs at 1. IDs from before
    /// a reset belong to a different tracking session.
    pub fn reset(&mut self) {
        self.tracks.clear();
        self.last_timestamp_s = None;
        self.next_id = 1;
        self.diagnostics = AssociationDiagnostics::default();
        self.associations.clear();
    }

    pub fn update(
        &mut self,
        timestamp_s: f64,
        detections: &[Detection],
    ) -> Result<Vec<TrackedObject>, TrackingError> {
        self.update_frame(timestamp_s, detections, None)
    }

    /// Optionally supply one RGB sample or None per detection in input order.
    /// Color adds at most four ranking units after all ordinary gates pass.
    /// Low-confidence matches in the two-stage policy ignore color entirely.
    /// Missing samples add zero cost and leave the track's estimate unchanged.
    pub fn update_with_appearance(
        &mut self,
        timestamp_s: f64,
        detections: &[Detection],
        appearance_rgb: &[Option<[u8; 3]>],
    ) -> Result<Vec<TrackedObject>, TrackingError> {
        if appearance_rgb.len() != detections.len() {
            return Err(TrackingError::InvalidInput(
                "appearance_rgb must have one entry per detection",
            ));
        }
        self.update_frame(timestamp_s, detections, Some(appearance_rgb))
    }

    fn update_frame(
        &mut self,
        timestamp_s: f64,
        detections: &[Detection],
        colors: Colors<'_>,
    ) -> Result<Vec<TrackedObject>, TrackingError> {
        if !timestamp_s.is_finite() || timestamp_s < 0.0 {
            return Err(TrackingError::InvalidInput(
                "timestamp_s must be finite and nonnegative",
            ));
        }
        if self
            .last_timestamp_s
            .is_some_and(|previous| timestamp_s <= previous)
        {
            return Err(TrackingError::InvalidInput(
                "timestamps must be strictly increasing",
            ));
        }
        if detections.len() > self.config.max_detections {
            return Err(TrackingError::CapacityExceeded {
                kind: "detections",
                limit: self.config.max_detections,
                requested: detections.len(),
            });
        }
        let measurements: Vec<_> = detections
            .iter()
            .map(measurement)
            .collect::<Result<_, _>>()?;
        // Previous diagnostic ID lists are not needed by the tentative frame;
        // avoid cloning them just to replace them after a successful update.
        let mut working = Self {
            config: self.config.clone(),
            two_stage: self.two_stage,
            overlap: self.overlap,
            video_policy: self.video_policy,
            association_metric: self.association_metric,
            tracks: self.tracks.clone(),
            last_timestamp_s: self.last_timestamp_s,
            next_id: self.next_id,
            diagnostics: AssociationDiagnostics::default(),
            associations: Vec::new(),
        };
        let result = working.update_validated(timestamp_s, detections, &measurements, colors)?;
        *self = working;
        Ok(result)
    }

    fn update_validated(
        &mut self,
        timestamp_s: f64,
        detections: &[Detection],
        measurements: &[DVector<f64>],
        colors: Colors<'_>,
    ) -> Result<Vec<TrackedObject>, TrackingError> {
        let mut diagnostics = AssociationDiagnostics::default();
        let mut associations = Vec::new();
        // Retain only confirmed tracks beyond ordinary active expiry. A lost
        // track still counts against the same bounded storage capacity.
        self.tracks.retain(|track| {
            let limit = match self.two_stage {
                Some(stage) if track.hits >= self.config.min_hits => stage.max_lost_age_s,
                _ => self.config.max_age_s,
            };
            let retained = timestamp_s - track.last_seen_s <= limit;
            if !retained {
                diagnostics.expired_track_ids.push(track.id);
            }
            retained
        });
        if let Some(previous) = self.last_timestamp_s {
            if !self.tracks.is_empty() {
                let (f, q) =
                    process_model(timestamp_s - previous, &self.config, self.video_policy)?;
                for track in &mut self.tracks {
                    track.filter.set_process_model(f.clone(), q.clone())?;
                    track.filter.predict(None, None, 1.0)?;
                }
            }
        }

        let assignments = match self.two_stage {
            Some(stage) => associate_two_stage(
                &mut self.tracks,
                detections,
                measurements,
                colors,
                timestamp_s,
                &self.config,
                &stage,
                self.association_metric,
                self.overlap,
                self.video_policy,
                &mut diagnostics,
            )?,
            None => {
                let assignments = associate(
                    &self.tracks,
                    detections,
                    measurements,
                    colors,
                    &self.config,
                    self.association_metric,
                )?;
                diagnostics.single_stage_matches = assignments.iter().flatten().count();
                assignments
            }
        };
        let mut matched = vec![false; detections.len()];
        for (track, assignment) in self.tracks.iter_mut().zip(assignments) {
            track.observed = assignment.is_some();
            if let Some(index) = assignment {
                let reactivated = timestamp_s - track.last_seen_s > self.config.max_age_s;
                if reactivated {
                    diagnostics.reactivated_track_ids.push(track.id);
                }
                track.filter.update(Some(&measurements[index]))?;
                track.last_box = detections[index].bbox;
                track.hits = track
                    .hits
                    .checked_add(1)
                    .ok_or(TrackingError::CounterOverflow("track hit count"))?;
                track.last_seen_s = timestamp_s;
                track.confidence = detections[index].confidence;
                track.class_id = track.class_id.or(detections[index].class_id);
                matched[index] = true;
                let stage = match self.two_stage {
                    None => AssociationStage::SingleStage,
                    Some(_) if reactivated => AssociationStage::Reactivation,
                    Some(stage)
                        if detections[index].confidence < stage.high_confidence_threshold =>
                    {
                        AssociationStage::LowConfidence
                    }
                    Some(_) => AssociationStage::HighConfidence,
                };
                if stage != AssociationStage::LowConfidence {
                    if let Some(rgb) = colors.and_then(|c| c[index]) {
                        track.observe_color(rgb);
                    }
                }
                associations.push(DetectionAssociation {
                    detection_index: index,
                    track_id: track.id,
                    stage,
                });
            } else {
                track.filter.update(None)?;
            }
        }

        let births = detections
            .iter()
            .enumerate()
            .map(|(index, detection)| {
                if matched[index] {
                    false
                } else if self
                    .two_stage
                    .is_some_and(|stage| detection.confidence < stage.new_track_threshold)
                {
                    diagnostics.suppressed_births += 1;
                    false
                } else {
                    true
                }
            })
            .filter(|&birth| birth)
            .count();
        let requested = self.tracks.len() + births;
        if requested > self.config.max_tracks {
            return Err(TrackingError::CapacityExceeded {
                kind: "tracks",
                limit: self.config.max_tracks,
                requested,
            });
        }
        for (index, detection) in detections.iter().enumerate() {
            if matched[index]
                || self
                    .two_stage
                    .is_some_and(|stage| detection.confidence < stage.new_track_threshold)
            {
                continue;
            }
            let following_id = self
                .next_id
                .checked_add(1)
                .ok_or(TrackingError::IdExhausted)?;
            self.tracks.push(Track {
                id: self.next_id,
                filter: birth_filter(&measurements[index], &self.config)?,
                last_box: detection.bbox,
                color: colors.and_then(|c| c[index]).map(|rgb| rgb.map(f64::from)),
                class_id: detection.class_id,
                confidence: detection.confidence,
                created_s: timestamp_s,
                last_seen_s: timestamp_s,
                hits: 1,
                observed: true,
            });
            diagnostics.new_track_ids.push(self.next_id);
            associations.push(DetectionAssociation {
                detection_index: index,
                track_id: self.next_id,
                stage: AssociationStage::Birth,
            });
            self.next_id = following_id;
        }
        diagnostics.lost_track_ids = self
            .tracks
            .iter()
            .filter(|track| timestamp_s - track.last_seen_s > self.config.max_age_s)
            .map(|track| track.id)
            .collect();
        let active_count = self.tracks.len() - diagnostics.lost_track_ids.len();
        let mut results = Vec::with_capacity(active_count);
        for track in &self.tracks {
            // Validate retained predictions too, so a successful frame cannot
            // leave an unrepresentable box hidden in the lost-track pool.
            let snapshot = tracked_object(track, timestamp_s, &self.config)?;
            if timestamp_s - track.last_seen_s <= self.config.max_age_s {
                results.push(snapshot);
            }
        }
        self.last_timestamp_s = Some(timestamp_s);
        self.diagnostics = diagnostics;
        associations.sort_unstable_by_key(|association| association.detection_index);
        self.associations = associations;
        Ok(results)
    }
}

fn measurement(detection: &Detection) -> Result<DVector<f64>, TrackingError> {
    if !detection.confidence.is_finite() || !(0.0..=1.0).contains(&detection.confidence) {
        return Err(TrackingError::InvalidInput(
            "confidence must be finite and in [0, 1]",
        ));
    }
    let b = detection.bbox;
    if [b.x_min, b.y_min, b.x_max, b.y_max]
        .iter()
        .any(|value| !value.is_finite())
    {
        return Err(TrackingError::InvalidInput(
            "box coordinates must be finite",
        ));
    }
    let width = b.x_max - b.x_min;
    let height = b.y_max - b.y_min;
    if !width.is_finite() || !height.is_finite() || width <= 0.0 || height <= 0.0 {
        return Err(TrackingError::InvalidInput(
            "boxes must have finite positive width and height",
        ));
    }
    // Taking half of each endpoint avoids overflowing their sum.
    Ok(DVector::from_vec(vec![
        b.x_min * 0.5 + b.x_max * 0.5,
        b.y_min * 0.5 + b.y_max * 0.5,
        width,
        height,
    ]))
}

fn birth_filter(z: &DVector<f64>, config: &TrackerConfig) -> Result<KalmanFilter, TrackingError> {
    let x = DVector::from_vec(vec![z[0], 0.0, z[1], 0.0, z[2], z[3]]);
    let p = DMatrix::from_diagonal(&DVector::from_vec(vec![
        config.measurement_variance,
        config.initial_velocity_variance,
        config.measurement_variance,
        config.initial_velocity_variance,
        config.measurement_variance,
        config.measurement_variance,
    ]));
    let mut h = DMatrix::zeros(4, 6);
    for (row, col) in [0, 2, 4, 5].into_iter().enumerate() {
        h[(row, col)] = 1.0;
    }
    Ok(KalmanFilter::new(
        x,
        p,
        DMatrix::identity(6, 6),
        DMatrix::zeros(6, 6),
        h,
        DMatrix::identity(4, 4) * config.measurement_variance,
    )?)
}

fn process_model(
    dt: f64,
    config: &TrackerConfig,
    policy: VideoPolicy,
) -> Result<(DMatrix<f64>, DMatrix<f64>), TrackingError> {
    let mut f = DMatrix::identity(6, 6);
    f[(0, 1)] = dt;
    f[(2, 3)] = dt;
    let centers = q_continuous_white_noise(2, dt, config.acceleration_spectral_density, 2, true)?;
    let mut q = DMatrix::zeros(6, 6);
    for row in 0..4 {
        for col in 0..4 {
            q[(row, col)] = centers[(row, col)];
        }
    }
    // Independent random walks absorb center jitter without projecting
    // it forward as velocity across the entire occlusion.
    let center_noise = match policy {
        VideoPolicy::Dense { .. } => 1.0,
        VideoPolicy::SharedMotion { fps } => 0.1 * fps,
        _ => 0.0,
    };
    if center_noise > 0.0 {
        let jitter = center_noise * config.measurement_variance * dt;
        q[(0, 0)] += jitter;
        q[(2, 2)] += jitter;
    }
    q[(4, 4)] = config.size_spectral_density * dt;
    q[(5, 5)] = q[(4, 4)];
    ensure_finite_matrix("tracker process covariance", &q)?;
    Ok((f, q))
}

fn tracked_object(
    track: &Track,
    timestamp_s: f64,
    config: &TrackerConfig,
) -> Result<TrackedObject, TrackingError> {
    let x = track.filter.x();
    let bbox = BoundingBox {
        x_min: x[0] - x[4] * 0.5,
        y_min: x[2] - x[5] * 0.5,
        x_max: x[0] + x[4] * 0.5,
        y_max: x[2] + x[5] * 0.5,
    };
    if x[4] <= 0.0
        || x[5] <= 0.0
        || [bbox.x_min, bbox.y_min, bbox.x_max, bbox.y_max]
            .iter()
            .any(|v| !v.is_finite())
        || bbox.x_max <= bbox.x_min
        || bbox.y_max <= bbox.y_min
    {
        return Err(FilterError::Numerical(
            "tracker produced an unrepresentable or nonpositive box",
        )
        .into());
    }
    Ok(TrackedObject {
        id: track.id,
        bbox,
        class_id: track.class_id,
        confidence: track.confidence,
        last_seen_s: track.last_seen_s,
        age_s: timestamp_s - track.created_s,
        hits: track.hits,
        confirmed: track.hits >= config.min_hits,
        observed: track.observed,
        velocity_x: x[1],
        velocity_y: x[3],
    })
}

struct Projection {
    mean: DVector<f64>,
    lower: DMatrix<f64>,
    log_determinant: Option<f64>,
}

impl Projection {
    fn new(
        filter: &KalmanFilter,
        association_metric: AssociationMetric,
    ) -> Result<Self, TrackingError> {
        let mean = filter.h() * filter.x();
        if mean.iter().any(|value| !value.is_finite()) {
            return Err(FilterError::NonFinite("tracker projected measurement").into());
        }
        let cross = filter.p() * filter.h().transpose();
        let mut covariance = filter.h() * cross + filter.r();
        for row in 0..4 {
            for col in 0..row {
                let average = covariance[(row, col)] * 0.5 + covariance[(col, row)] * 0.5;
                covariance[(row, col)] = average;
                covariance[(col, row)] = average;
            }
        }
        ensure_finite_matrix("tracker innovation covariance", &covariance)?;
        let factor = covariance
            .cholesky()
            .ok_or(FilterError::SingularInnovation)?;
        let lower = factor.l();
        let log_determinant = match association_metric {
            AssociationMetric::Mahalanobis => None,
            AssociationMetric::GaussianLikelihood => {
                // Work from the existing Cholesky factor instead of forming a
                // determinant, which could overflow or underflow even when its
                // logarithm is representable. Do not add this work to default
                // Mahalanobis association.
                let value = 2.0 * (0..4).map(|index| lower[(index, index)].ln()).sum::<f64>();
                if !value.is_finite() {
                    return Err(FilterError::Numerical(
                        "tracker innovation log determinant is not finite",
                    )
                    .into());
                }
                Some(value)
            }
        };
        Ok(Self {
            mean,
            lower,
            log_determinant,
        })
    }

    fn distance(&self, z: &DVector<f64>) -> Result<f64, TrackingError> {
        let residual = z - &self.mean;
        let whitened = self
            .lower
            .solve_lower_triangular(&residual)
            .ok_or(FilterError::SingularInnovation)?;
        let distance = whitened.norm_squared();
        if !distance.is_finite() {
            return Err(FilterError::Numerical("tracker innovation distance overflowed").into());
        }
        Ok(distance)
    }

    fn association_cost(&self, distance: f64) -> Result<f64, TrackingError> {
        match self.log_determinant {
            None => Ok(distance),
            Some(log_determinant) => {
                let cost = distance + log_determinant;
                if !cost.is_finite() {
                    return Err(FilterError::Numerical(
                        "tracker Gaussian association cost is not finite",
                    )
                    .into());
                }
                Ok(cost)
            }
        }
    }
}

#[derive(Clone, Copy)]
struct OverlapPass {
    floor: f64,
    weighted: bool,
}

impl OverlapPass {
    fn cost(self, iou: f64, confidence: f64, color_cost: f64) -> Option<f64> {
        let similarity = if self.weighted { iou * confidence } else { iou };
        // RGB cost is in [0,4]. Normalize it to the overlap scale.
        let benefit = similarity - color_cost * 0.25 - self.floor;
        (benefit > 0.0).then_some(1.0 - benefit)
    }
}

/// Reuse each predicted measurement factor across the confidence passes.
struct AssociationFrame<'a> {
    tracks: &'a mut [Track],
    detections: &'a [Detection],
    measurements: &'a [DVector<f64>],
    config: &'a TrackerConfig,
    timestamp_s: f64,
    association_metric: AssociationMetric,
    video_policy: VideoPolicy,
    projections: Vec<Projection>,
}

impl AssociationFrame<'_> {
    /// The first assignment only estimates displacement. No hit counters,
    /// diagnostics, colors or detection links are committed from this pass.
    fn shift_predictions(
        &mut self,
        active: &[usize],
        provisional: &[Option<usize>],
    ) -> Result<bool, TrackingError> {
        let mut dx = Vec::new();
        let mut dy = Vec::new();
        for (&index, &assignment) in active.iter().zip(provisional) {
            let Some(row) = assignment else { continue };
            let track = &self.tracks[index];
            if track.observed && track.hits >= self.config.min_hits {
                let mean = &self.projections[index].mean;
                dx.push(self.measurements[row][0] - mean[0]);
                dy.push(self.measurements[row][1] - mean[1]);
            }
        }
        if dx.len() < 3 {
            return Ok(false);
        }
        fn median(mut values: Vec<f64>) -> f64 {
            values.sort_unstable_by(f64::total_cmp);
            let n = values.len();
            values[(n - 1) / 2].midpoint(values[n / 2])
        }
        let (x, y) = (median(dx), median(dy));
        if x == 0.0 && y == 0.0 {
            return Ok(false);
        }
        for (track, projection) in self.tracks.iter_mut().zip(&mut self.projections) {
            let mut state = track.filter.x().clone();
            state[0] += x;
            state[2] += y;
            // Condition on this translation. Only the mean moves, so the
            // innovation covariance factor remains valid for the next pass.
            track.filter.reset(state, track.filter.p().clone())?;
            projection.mean[0] += x;
            projection.mean[1] += y;
        }
        Ok(true)
    }

    fn subset(
        &self,
        track_indices: &[usize],
        detection_indices: &[usize],
        min_reactivation_iou: Option<f64>,
        overlap: Option<OverlapPass>,
        colors: Colors<'_>,
    ) -> Result<Vec<Option<usize>>, TrackingError> {
        let rows = track_indices.len();
        let count = detection_indices.len();
        if rows == 0 || count == 0 {
            return Ok(vec![None; rows]);
        }
        let columns = count + rows;
        // With overlap assignment a row may decline a weak match. Unavailable
        // edges cost 2, unmatched columns cost 1 and valid edges cost less.
        let unavailable = if overlap.is_some() { 2.0 } else { f64::NAN };
        let mut costs = vec![unavailable; rows * columns];
        for (row, &track_index) in track_indices.iter().enumerate() {
            let track = &self.tracks[track_index];
            let mut overlap = overlap;
            if let Some(pass) = &mut overlap {
                if let VideoPolicy::Dense { frame_s } = self.video_policy {
                    // A private unmatched column avoids a large tie between
                    // retained tracks that have no viable candidate.
                    costs[row * columns + count + row] = 1.0;
                    let gap_s = self.timestamp_s - track.last_seen_s - frame_s;
                    pass.floor += 0.12 * (gap_s / 0.4).clamp(0.0, 1.0);
                    if track.hits < self.config.min_hits {
                        pass.floor += 0.1;
                    }
                } else {
                    costs[row * columns + count..(row + 1) * columns].fill(1.0);
                }
            }
            let predicted_box = if min_reactivation_iou.is_some() || overlap.is_some() {
                Some(tracked_object(track, self.timestamp_s, self.config)?.bbox)
            } else {
                None
            };
            for (col, &detection_index) in detection_indices.iter().enumerate() {
                let detection = &self.detections[detection_index];
                if matches!((track.class_id, detection.class_id), (Some(a), Some(b)) if a != b) {
                    continue;
                }
                let mut iou = predicted_box.map_or(0.0, |bbox| box_iou(bbox, detection.bbox));
                if let Some(limit) = min_reactivation_iou {
                    if self.video_policy == VideoPolicy::ObservationRecovery
                        && iou < limit
                        // Compare the inclusive deadline directly. Subtracting
                        // timestamps such as 8.3 and 7.3 can round above 1.
                        && self.timestamp_s <= track.last_seen_s + 1.0
                    {
                        let observed = box_iou(track.last_box, detection.bbox);
                        if observed >= 0.6 {
                            iou = 0.5 * observed;
                        }
                    }
                    if iou < limit {
                        continue;
                    }
                }
                let color = track.color_cost(colors, detection_index);
                let overlap_cost = if let Some(pass) = overlap {
                    let Some(cost) = pass.cost(iou, detection.confidence, color) else {
                        continue;
                    };
                    Some(cost)
                } else {
                    None
                };
                let projection = &self.projections[track_index];
                let distance = projection.distance(&self.measurements[detection_index])?;
                if distance <= self.config.max_mahalanobis_squared {
                    costs[row * columns + col] = match overlap_cost {
                        Some(cost) if matches!(self.video_policy, VideoPolicy::Dense { .. }) => {
                            // Use the four-coordinate innovation to break close
                            // overlap contests. Bound its effect to 0.05 IoU.
                            let cost = cost + 0.05 * (distance / 12.0).min(1.0);
                            if cost >= 1.0 {
                                continue;
                            }
                            cost
                        }
                        Some(cost) => cost,
                        None => projection.association_cost(distance)? + color,
                    };
                }
            }
        }
        let chosen = if overlap.is_some() {
            minimum_cost_assignment(&costs, rows, columns)?
                .into_iter()
                .map(|col| (col < count).then_some(col))
                .collect()
        } else {
            assign_with_metric(&mut costs, rows, count, self.association_metric)?
        };
        Ok(chosen
            .into_iter()
            .map(|assignment| assignment.map(|column| detection_indices[column]))
            .collect())
    }
}

#[allow(clippy::too_many_arguments)]
fn associate_two_stage(
    tracks: &mut [Track],
    detections: &[Detection],
    measurements: &[DVector<f64>],
    colors: Colors<'_>,
    timestamp_s: f64,
    config: &TrackerConfig,
    stage: &TwoStageConfig,
    association_metric: AssociationMetric,
    overlap: Option<OverlapConfig>,
    video_policy: VideoPolicy,
    diagnostics: &mut AssociationDiagnostics,
) -> Result<Vec<Option<usize>>, TrackingError> {
    let mut assignments = vec![None; tracks.len()];
    let mut high = Vec::new();
    let mut low = Vec::new();
    for (index, detection) in detections.iter().enumerate() {
        if detection.confidence >= stage.high_confidence_threshold {
            high.push(index);
        } else if detection.confidence >= stage.low_confidence_threshold {
            low.push(index);
        } else {
            diagnostics.ignored_detections += 1;
        }
    }
    if tracks.is_empty() || (high.is_empty() && low.is_empty()) {
        return Ok(assignments);
    }
    let mut frame = AssociationFrame {
        detections,
        measurements,
        config,
        timestamp_s,
        association_metric,
        video_policy,
        projections: tracks
            .iter()
            .map(|track| Projection::new(&track.filter, association_metric))
            .collect::<Result<_, _>>()?,
        tracks,
    };

    let high_overlap = overlap.map(|o| OverlapPass {
        floor: o.high_min_iou,
        weighted: o.weight_by_confidence,
    });
    if matches!(video_policy, VideoPolicy::Dense { .. }) {
        // All scores qualify. The shared overlap floor also enforces the
        // reactivation gate, with an extra cost for stale predictions.
        let all: Vec<_> = (0..frame.tracks.len()).collect();
        let joint = frame.subset(&all, &high, None, high_overlap, colors)?;
        diagnostics.high_confidence_matches = joint.iter().flatten().count();
        return Ok(joint);
    }

    // First confidence stage: protect active identities before offering
    // remaining high-confidence detections to the retained lost pool.
    let (active, lost): (Vec<_>, Vec<_>) = (0..frame.tracks.len())
        .partition(|&index| timestamp_s - frame.tracks[index].last_seen_s <= config.max_age_s);
    let low_overlap = overlap.map(|o| OverlapPass {
        floor: o.low_min_iou,
        weighted: false,
    });
    let mut used = vec![false; detections.len()];
    let mut strong = frame.subset(&active, &high, None, high_overlap, colors)?;
    if matches!(video_policy, VideoPolicy::SharedMotion { .. })
        && frame.shift_predictions(&active, &strong)?
    {
        strong = frame.subset(&active, &high, None, high_overlap, colors)?;
    }
    for (&index, assignment) in active.iter().zip(strong) {
        if let Some(detection) = assignment {
            assignments[index] = Some(detection);
            used[detection] = true;
            diagnostics.high_confidence_matches += 1;
        }
    }
    let remaining_high: Vec<_> = high.into_iter().filter(|&index| !used[index]).collect();
    for (&index, assignment) in lost.iter().zip(frame.subset(
        &lost,
        &remaining_high,
        Some(stage.min_reactivation_iou),
        high_overlap,
        colors,
    )?) {
        if let Some(detection) = assignment {
            assignments[index] = Some(detection);
            diagnostics.high_confidence_matches += 1;
        }
    }

    // Second confidence stage: weak evidence may maintain an established
    // active track, but cannot confirm a tentative one or reactivate a lost ID.
    let remaining_active: Vec<_> = active
        .into_iter()
        .filter(|&index| {
            assignments[index].is_none() && frame.tracks[index].hits >= config.min_hits
        })
        .collect();
    for (&index, assignment) in remaining_active.iter().zip(frame.subset(
        &remaining_active,
        &low,
        None,
        low_overlap,
        None,
    )?) {
        if let Some(detection) = assignment {
            assignments[index] = Some(detection);
            diagnostics.low_confidence_matches += 1;
        }
    }
    Ok(assignments)
}

/// Axis-wise scaling avoids overflowing box areas for finite large boxes.
fn box_iou(a: BoundingBox, b: BoundingBox) -> f64 {
    let width_a = a.x_max - a.x_min;
    let width_b = b.x_max - b.x_min;
    let height_a = a.y_max - a.y_min;
    let height_b = b.y_max - b.y_min;
    let width_scale = width_a.max(width_b);
    let height_scale = height_a.max(height_b);
    let overlap_width = (a.x_max.min(b.x_max) - a.x_min.max(b.x_min)).max(0.0);
    let overlap_height = (a.y_max.min(b.y_max) - a.y_min.max(b.y_min)).max(0.0);
    let intersection = (overlap_width / width_scale) * (overlap_height / height_scale);
    let area_a = (width_a / width_scale) * (height_a / height_scale);
    let area_b = (width_b / width_scale) * (height_b / height_scale);
    let union = area_a + area_b - intersection;
    if union > 0.0 {
        (intersection / union).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn associate(
    tracks: &[Track],
    detections: &[Detection],
    measurements: &[DVector<f64>],
    colors: Colors<'_>,
    config: &TrackerConfig,
    association_metric: AssociationMetric,
) -> Result<Vec<Option<usize>>, TrackingError> {
    let rows = tracks.len();
    let detections_count = detections.len();
    if rows == 0 || detections_count == 0 {
        return Ok(vec![None; rows]);
    }
    let columns = detections_count + rows;
    // NaN marks an unavailable edge only while constructing this private
    // matrix. The assignment solver receives finite costs exclusively.
    let mut costs = vec![f64::NAN; rows * columns];
    for (row, track) in tracks.iter().enumerate() {
        let projection = Projection::new(&track.filter, association_metric)?;
        for (col, detection) in detections.iter().enumerate() {
            if matches!((track.class_id, detection.class_id), (Some(a), Some(b)) if a != b) {
                continue;
            }
            let distance = projection.distance(&measurements[col])?;
            if distance <= config.max_mahalanobis_squared {
                costs[row * columns + col] =
                    projection.association_cost(distance)? + track.color_cost(colors, col);
            }
        }
    }
    assign_with_metric(&mut costs, rows, detections_count, association_metric)
}

fn assign_with_metric(
    costs: &mut [f64],
    rows: usize,
    detections: usize,
    association_metric: AssociationMetric,
) -> Result<Vec<Option<usize>>, TrackingError> {
    if association_metric == AssociationMetric::GaussianLikelihood {
        let columns = detections + rows;
        let mut minimum = 0.0_f64;
        let mut scale = 1.0_f64;
        for row in 0..rows {
            for col in 0..detections {
                let cost = costs[row * columns + col];
                if !cost.is_nan() {
                    if !cost.is_finite() {
                        return Err(FilterError::Numerical(
                            "invalid tracker Gaussian association cost",
                        )
                        .into());
                    }
                    minimum = minimum.min(cost);
                    scale = scale.max(cost.abs());
                }
            }
        }
        if minimum < 0.0 {
            // One global affine transformation preserves total-cost order
            // among matchings of the same cardinality. A per-row shift would
            // change which tracks are left unmatched. Divide before shifting
            // so extreme finite signed costs cannot overflow on subtraction.
            let offset = minimum / scale;
            for row in 0..rows {
                for col in 0..detections {
                    let cost = &mut costs[row * columns + col];
                    if !cost.is_nan() {
                        *cost = *cost / scale - offset;
                    }
                }
            }
        }
    }
    // The legacy path reaches this function without changing any cost.
    assign_with_unmatched(costs, rows, detections)
}

fn assign_with_unmatched(
    costs: &mut [f64],
    rows: usize,
    detections: usize,
) -> Result<Vec<Option<usize>>, TrackingError> {
    let columns = detections + rows;
    let mut scale = 1.0_f64;
    for row in 0..rows {
        for col in 0..detections {
            let cost = costs[row * columns + col];
            if !cost.is_nan() {
                if !cost.is_finite() || cost < 0.0 {
                    return Err(FilterError::Numerical("invalid tracker association cost").into());
                }
                scale = scale.max(cost);
            }
        }
    }
    // Every valid edge costs <=1. One extra dummy costs > the sum of all
    // possible valid edges, giving cardinality priority over distance.
    let dummy_cost = rows as f64 + 1.0;
    let invalid_cost = 2.0 * dummy_cost + 1.0;
    for row in 0..rows {
        for col in 0..columns {
            let cost = &mut costs[row * columns + col];
            *cost = if col >= detections {
                dummy_cost
            } else if cost.is_nan() {
                invalid_cost
            } else {
                *cost / scale
            };
        }
    }
    minimum_cost_assignment(costs, rows, columns)?
        .into_iter()
        .enumerate()
        .map(|(row, col)| {
            if col >= detections {
                Ok(None)
            } else if costs[row * columns + col] < dummy_cost {
                Ok(Some(col))
            } else {
                Err(FilterError::Numerical("assignment selected an unavailable edge").into())
            }
        })
        .collect()
}

/// Rectangular shortest-augmenting-path Hungarian algorithm, rows <= columns.
/// Rows/columns are one-indexed internally; column zero is the augmenting root.
fn minimum_cost_assignment(
    costs: &[f64],
    rows: usize,
    columns: usize,
) -> Result<Vec<usize>, TrackingError> {
    let mut u = vec![0.0; rows + 1];
    let mut v = vec![0.0; columns + 1];
    let mut matched_row = vec![0; columns + 1];
    let mut predecessor = vec![0; columns + 1];
    for row in 1..=rows {
        matched_row[0] = row;
        let mut col = 0;
        let mut minimum = vec![f64::INFINITY; columns + 1];
        let mut used = vec![false; columns + 1];
        loop {
            used[col] = true;
            let current_row = matched_row[col];
            let mut delta = f64::INFINITY;
            let mut next_col = 0;
            for candidate in 1..=columns {
                if !used[candidate] {
                    let reduced = costs[(current_row - 1) * columns + candidate - 1]
                        - u[current_row]
                        - v[candidate];
                    if reduced < minimum[candidate] {
                        minimum[candidate] = reduced;
                        predecessor[candidate] = col;
                    }
                    if minimum[candidate] < delta {
                        delta = minimum[candidate];
                        next_col = candidate;
                    }
                }
            }
            if !delta.is_finite() {
                return Err(FilterError::Numerical(
                    "tracker assignment has no finite augmentation",
                )
                .into());
            }
            for candidate in 0..=columns {
                if used[candidate] {
                    u[matched_row[candidate]] += delta;
                    v[candidate] -= delta;
                } else {
                    minimum[candidate] -= delta;
                }
            }
            col = next_col;
            if matched_row[col] == 0 {
                break;
            }
        }
        loop {
            let previous = predecessor[col];
            matched_row[col] = matched_row[previous];
            col = previous;
            if col == 0 {
                break;
            }
        }
    }
    let mut assignments = vec![0; rows];
    for col in 1..=columns {
        if matched_row[col] != 0 {
            assignments[matched_row[col] - 1] = col - 1;
        }
    }
    Ok(assignments)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn detection(cx: f64, cy: f64, width: f64, height: f64, class_id: Option<u32>) -> Detection {
        Detection {
            bbox: BoundingBox {
                x_min: cx - width * 0.5,
                y_min: cy - height * 0.5,
                x_max: cx + width * 0.5,
                y_max: cy + height * 0.5,
            },
            confidence: 0.9,
            class_id,
        }
    }

    fn box_at(cx: f64) -> Detection {
        detection(cx, 0.0, 10.0, 20.0, Some(1))
    }

    fn carton(cx: f64) -> Detection {
        detection(cx, 160.0, 40.0, 80.0, Some(1))
    }

    fn before_gap() -> MultiObjectTracker {
        before_gap_at(0.0)
    }

    fn before_gap_at(start: f64) -> MultiObjectTracker {
        let mut tracker = MultiObjectTracker::for_video(416, 416, 10.0).unwrap();
        for i in 0..9 {
            tracker
                .update_with_appearance(
                    start + i as f64 / 10.0,
                    &[carton(60.0 + 6.0 * i as f64)],
                    &[Some([0; 3])],
                )
                .unwrap();
        }
        for i in 9..14 {
            tracker.update(start + i as f64 / 10.0, &[]).unwrap();
        }
        tracker
    }

    #[test]
    fn recovery_deadline_includes_one_second_at_a_nonzero_time_origin() {
        let mut tracker = before_gap_at(6.5).with_observation_recovery().unwrap();
        tracker.update(8.3, &[carton(114.0)]).unwrap();
        assert_eq!(tracker.diagnostics().reactivated_track_ids, [1]);
    }

    #[test]
    fn last_observation_can_recover_a_stop_or_turn_behind_a_guard() {
        let mut original = before_gap();
        let initial = original.clone().with_observation_recovery().unwrap();
        original.update(1.5, &[carton(114.0)]).unwrap();
        assert_eq!(original.associations()[0].track_id, 2);
        for step in [0.0, -6.0] {
            let mut tracker = initial.clone();
            for i in 0..6 {
                let time = (15 + i) as f64 / 10.0;
                let part = carton(114.0 + step * i as f64);
                tracker.update(time, &[part]).unwrap();
                assert_eq!(tracker.associations()[0].track_id, 1);
                if i == 0 {
                    assert_eq!(
                        tracker.associations()[0].stage,
                        AssociationStage::Reactivation
                    );
                    assert_eq!(tracker.diagnostics().reactivated_track_ids, [1]);
                }
                let saved = tracker.clone();
                assert!(tracker.update(time, &[carton(80.0)]).is_err());
                assert_unchanged(&tracker, &saved);
            }
        }
    }

    #[test]
    fn observation_recovery_is_bounded_and_prefers_a_good_prediction() {
        let initial = before_gap().with_observation_recovery().unwrap();
        // The last observation was centered at 108 at t=0.8. A 10 pixel
        // shift on these 40 pixel boxes gives exactly 0.60 IoU.
        for (time, center, expected) in [(1.8, 118.0, 1), (1.81, 118.0, 2), (1.8, 118.1, 2)] {
            let mut tracker = initial.clone();
            tracker.update(time, &[carton(center)]).unwrap();
            assert_eq!(tracker.associations()[0].track_id, expected);
        }
        // At t=1.5 a continuing carton should be near 150. A new carton at
        // 108 qualifies for recovery but must not win over that prediction.
        let mut tracker = initial;
        tracker
            .update(1.5, &[carton(108.0), carton(150.0)])
            .unwrap();
        assert_eq!(tracker.associations()[0].track_id, 2);
        assert_eq!(tracker.associations()[1].track_id, 1);
    }

    #[test]
    fn observation_recovery_preserves_gates_retention_and_active_priority() {
        assert!(MultiObjectTracker::new(TrackerConfig::default())
            .unwrap()
            .with_observation_recovery()
            .is_err());
        let initial = before_gap().with_observation_recovery().unwrap();
        for reason in ["weak", "class", "color", "motion", "expired"] {
            let mut tracker = initial.clone();
            let mut row = carton(114.0);
            let mut color = None;
            let mut time = 1.5;
            match reason {
                "weak" => row.confidence = 0.4,
                "class" => row.class_id = Some(2),
                "color" => color = Some([255; 3]),
                "motion" => tracker.config.max_mahalanobis_squared = 0.01,
                "expired" => time = 2.4,
                _ => unreachable!(),
            }
            tracker
                .update_with_appearance(time, &[row], &[color])
                .unwrap();
            assert!(
                tracker.diagnostics().reactivated_track_ids.is_empty(),
                "{reason}"
            );
            assert!(
                tracker.associations().iter().all(|a| a.track_id != 1),
                "{reason}"
            );
        }
        let mut tracker = initial;
        tracker.update(1.4, &[carton(86.0)]).unwrap();
        tracker.update(1.5, &[carton(105.0)]).unwrap();
        assert_eq!(tracker.associations().len(), 1);
        assert_eq!(tracker.associations()[0].track_id, 2);
        assert_eq!(tracker.diagnostics().lost_track_ids, [1]);
    }

    #[test]
    fn video_configuration_is_validated_and_scales_motion_in_source_pixels() {
        for fps in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(MultiObjectTracker::for_video(416, 240, fps).is_err());
        }
        assert!(MultiObjectTracker::for_video(0, 240, 30.0).is_err());
        assert!(MultiObjectTracker::for_video(416, 0, 30.0).is_err());
        let mut small = MultiObjectTracker::for_video(416, 240, 14.0).unwrap();
        let mut large = MultiObjectTracker::for_video(832, 480, 14.0).unwrap();
        assert_eq!(small.overlap_config(), Some(&OverlapConfig::default()));
        for (i, x) in [10.0, 12.0, 14.0, 16.0].into_iter().enumerate() {
            let time = i as f64 / 14.0;
            let a = small.update(time, &[box_at(x)]).unwrap();
            let b = large
                .update(time, &[detection(x * 2.0, 0.0, 20.0, 40.0, Some(1))])
                .unwrap();
            assert_eq!(small.associations(), large.associations());
            assert_eq!(a[0].id, 1);
            assert_eq!(a[0].confirmed, i > 0);
            assert_eq!(a[0].bbox.x_min * 2.0, b[0].bbox.x_min);
            assert_eq!(a[0].velocity_x * 2.0, b[0].velocity_x);
        }
    }

    #[test]
    fn unscored_video_preserves_metadata_without_using_it_for_assignment() {
        let mut t = MultiObjectTracker::for_unscored_video(416, 240, 10.0).unwrap();
        let zero = Detection {
            confidence: 0.0,
            ..box_at(50.0)
        };
        let mut scored = MultiObjectTracker::for_video(416, 240, 10.0).unwrap();
        assert!(scored.update(0.0, &[zero]).unwrap().is_empty());
        assert!(!t.update(0.0, &[zero]).unwrap()[0].confirmed);
        // The exact same box wins even against a nearby high score.
        let tracks = t.update(0.1, &[box_at(52.0), zero]).unwrap();
        assert!(tracks[0].confirmed);
        assert_eq!(tracks[0].confidence, 0.0);
        assert_eq!(t.associations()[1].track_id, 1);
        t.update(0.3, &[]).unwrap();
        let returned = t.update(0.4, &[zero]).unwrap();
        assert_eq!(returned[0].id, 1);
        assert_eq!(t.associations()[0].stage, AssociationStage::Reactivation);
        assert_eq!(t.diagnostics().ignored_detections, 0);
        let invalid = Detection {
            confidence: f64::NAN,
            ..zero
        };
        let before = t.clone();
        assert!(t.update(0.5, &[invalid]).is_err());
        assert_unchanged(&t, &before);
    }

    #[test]
    fn shared_motion_uses_only_confirmed_strong_matches_and_records_final_links_once() {
        let mut tracker = MultiObjectTracker::for_shared_motion_video(416, 240, 10.0).unwrap();
        assert!(tracker.clone().with_observation_recovery().is_err());
        let anchors = [box_at(20.0), box_at(60.0), box_at(100.0), box_at(140.0)];
        for t in [0.0, 0.1] {
            tracker.update(t, &anchors).unwrap();
        }
        // Two strong matches plus one weak match cannot move the fourth
        // prediction. The weak row can still maintain its own track.
        let mut sparse = tracker.clone();
        let tracks = sparse
            .update(0.2, &[box_at(23.0), box_at(63.0), scored(103.0, 0.3)])
            .unwrap();
        assert_eq!(sparse.diagnostics().low_confidence_matches, 1);
        assert_eq!(tracks[3].bbox, anchors[3].bbox);

        // The median is +3 pixels despite one anchor moving left.
        let tracks = tracker
            .update(0.2, &[box_at(23.0), box_at(63.0), box_at(98.0)])
            .unwrap();
        assert_eq!(tracks[3].bbox, box_at(143.0).bbox);
        assert!(!tracks[3].observed);
        assert_eq!(tracks[0].velocity_x, 0.0);
        assert_eq!(tracks[0].hits, 3);
        assert_eq!(tracker.associations().len(), 3);
        assert_eq!(tracker.diagnostics().high_confidence_matches, 3);
    }

    #[test]
    fn shared_motion_can_rescue_a_small_box_and_roll_back_after_translation() {
        let mut tracker = MultiObjectTracker::for_shared_motion_video(416, 240, 10.0).unwrap();
        tracker.config.max_tracks = 5;
        let scene = |dx| {
            [
                box_at(20.0 + dx),
                box_at(60.0 + dx),
                box_at(100.0 + dx),
                box_at(140.0 + dx),
                detection(180.0 + dx, 0.0, 2.0, 4.0, Some(1)),
            ]
        };
        for t in [0.0, 0.1] {
            tracker.update(t, &scene(0.0)).unwrap();
        }
        let before = tracker.clone();
        let mut extra = scene(4.0).to_vec();
        extra.push(box_at(300.0));
        assert!(matches!(
            tracker.update(0.2, &extra),
            Err(TrackingError::CapacityExceeded { .. })
        ));
        assert_unchanged(&tracker, &before);
        // Before compensation the small box has no overlap at all.
        let tracks = tracker.update(0.2, &scene(4.0)).unwrap();
        assert_eq!(tracks.len(), 5);
        assert!(tracks.iter().all(|t| t.observed && t.hits == 3));
        assert_eq!(tracker.associations()[4].track_id, 5);
        assert_eq!(tracker.diagnostics().high_confidence_matches, 5);
    }

    #[test]
    fn dense_joint_match_can_recover_an_id_before_an_active_neighbor_takes_it() {
        let mut ordinary = MultiObjectTracker::for_unscored_video(416, 240, 10.0).unwrap();
        let mut dense = MultiObjectTracker::for_dense_video(416, 240, 10.0).unwrap();
        for tracker in [&mut ordinary, &mut dense] {
            for t in [0.0, 0.1] {
                tracker.update(t, &[box_at(10.0), box_at(14.0)]).unwrap();
            }
            tracker.update(0.2, &[box_at(14.0)]).unwrap();
            tracker.update(0.3, &[scored(10.0, 0.0)]).unwrap();
            assert_eq!(tracker.associations().len(), 1);
            assert_eq!(tracker.diagnostics().high_confidence_matches, 1);
        }
        assert_eq!(ordinary.associations()[0].track_id, 2);
        assert_eq!(dense.diagnostics().reactivated_track_ids, [1]);
        assert_eq!(
            dense.associations()[0].stage,
            AssociationStage::Reactivation
        );
        assert_eq!(dense.associations()[0].track_id, 1);
    }

    #[test]
    fn dense_prefers_recent_evidence_in_a_tie_and_preserves_class_and_age_limits() {
        let mut tracker = MultiObjectTracker::for_dense_video(416, 240, 10.0).unwrap();
        assert!(tracker.clone().with_observation_recovery().is_err());
        for t in [0.0, 0.1] {
            tracker.update(t, &[box_at(10.0), box_at(14.0)]).unwrap();
        }
        tracker.update(0.2, &[box_at(14.0)]).unwrap();
        let mut tie = tracker.clone();
        tie.update(0.3, &[box_at(12.0)]).unwrap();
        assert_eq!(tie.associations()[0].track_id, 2);
        assert_eq!(tie.diagnostics().lost_track_ids, [1]);

        let mut mismatch = tracker.clone();
        let other = Detection {
            class_id: Some(2),
            ..box_at(10.0)
        };
        mismatch.update(0.3, &[other]).unwrap();
        assert_eq!(mismatch.associations()[0].stage, AssociationStage::Birth);
        tracker.update(2.601, &[box_at(10.0)]).unwrap();
        assert_eq!(tracker.diagnostics().expired_track_ids, [1]);
        assert_ne!(tracker.associations()[0].track_id, 1);
    }

    #[test]
    fn dense_handles_empty_frames_and_rolls_back_a_failed_assignment() {
        let mut tracker = MultiObjectTracker::for_dense_video(416, 240, 25.0).unwrap();
        tracker.config.max_tracks = 2;
        for t in [0.0, 0.04] {
            tracker.update(t, &[box_at(10.0), box_at(90.0)]).unwrap();
        }
        assert!(tracker.update(0.12, &[]).unwrap().is_empty());
        let before = tracker.clone();
        assert!(matches!(
            tracker.update(0.16, &[box_at(10.0), box_at(50.0)]),
            Err(TrackingError::CapacityExceeded { .. })
        ));
        assert_unchanged(&tracker, &before);
        let returned = tracker.update(0.16, &[scored(10.0, 0.0)]).unwrap();
        assert_eq!(returned[0].confidence, 0.0);
        assert_eq!(tracker.diagnostics().reactivated_track_ids, [1]);
        tracker.reset();
        assert_eq!(tracker.video_policy, before.video_policy);
        assert_eq!(tracker.update(0.0, &[box_at(50.0)]).unwrap()[0].id, 1);
    }

    #[test]
    fn video_weak_detections_cannot_refresh_an_unrelated_or_lost_track() {
        let mut tracker = MultiObjectTracker::for_video(416, 240, 30.0).unwrap();
        let strong = box_at(25.0);
        let weak = Detection {
            confidence: 0.4,
            ..strong
        };
        tracker.update(0.0, &[strong]).unwrap();
        tracker.update(0.03, &[strong]).unwrap();
        let unrelated = Detection {
            confidence: 0.4,
            ..box_at(32.0)
        };
        assert!(!tracker.update(0.06, &[unrelated]).unwrap()[0].observed);
        assert!(tracker.associations().is_empty());
        assert!(tracker.update(0.09, &[weak]).unwrap().is_empty());
        assert_eq!(tracker.lost_tracks().unwrap()[0].id, 1);
        tracker.update(0.12, &[weak, strong]).unwrap();
        assert_eq!(
            tracker.associations(),
            &[DetectionAssociation {
                track_id: 1,
                detection_index: 1,
                stage: AssociationStage::Reactivation,
            }]
        );
        tracker.reset();
        assert_eq!(tracker.overlap_config(), Some(&OverlapConfig::default()));
        assert!(tracker.update(0.0, &[weak]).unwrap().is_empty());
    }

    #[test]
    fn reconfigure_keeps_overlap_policy_and_clears_session_state() {
        let mut tracker = MultiObjectTracker::for_video(416, 416, 10.0).unwrap();
        tracker
            .update(0.0, &[detection(40.0, 160.0, 40.0, 80.0, Some(0))])
            .unwrap();
        assert_eq!(tracker.associations()[0].track_id, 1);
        let mut config = tracker.config().clone();
        config.max_age_s = 0.2;
        let mut stage = *tracker.two_stage_config().unwrap();
        stage.max_lost_age_s = 1.2;
        stage.new_track_threshold = 0.55;
        tracker
            .reconfigure(config, Some(stage), tracker.overlap_config().copied())
            .unwrap();
        assert_eq!(tracker.config().max_age_s, 0.2);
        assert_eq!(tracker.two_stage_config().unwrap().max_lost_age_s, 1.2);
        assert_eq!(tracker.overlap_config(), Some(&OverlapConfig::default()));
        tracker
            .update(0.0, &[detection(40.0, 160.0, 40.0, 80.0, Some(0))])
            .unwrap();
        assert_eq!(tracker.associations()[0].track_id, 1);
        assert!(tracker
            .reconfigure(
                TrackerConfig::default(),
                Some(TwoStageConfig::default()),
                None
            )
            .is_ok());
        let mut dense = MultiObjectTracker::for_dense_video(416, 416, 10.0).unwrap();
        assert!(dense
            .reconfigure(
                dense.config().clone(),
                dense.two_stage_config().copied(),
                None
            )
            .is_err());
    }

    #[test]
    fn overlap_floors_are_strict_and_color_cost_is_normalized() {
        for floor in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
            let invalid = OverlapConfig {
                low_min_iou: floor,
                ..OverlapConfig::default()
            };
            assert!(MultiObjectTracker::with_overlap(
                TrackerConfig::default(),
                TwoStageConfig::default(),
                invalid
            )
            .is_err());
        }
        let pass = OverlapPass {
            floor: 0.25,
            weighted: true,
        };
        assert_eq!(pass.cost(0.5, 0.5, 0.0), None);
        assert_eq!(pass.cost(1.0, 1.0, 0.0), Some(0.25));
        assert_eq!(pass.cost(1.0, 1.0, 1.0), Some(0.5));
        assert_eq!(pass.cost(1.0, 1.0, 4.0), None);
    }

    fn assert_unchanged(actual: &MultiObjectTracker, before: &MultiObjectTracker) {
        assert_eq!(actual.config, before.config);
        assert_eq!(actual.two_stage, before.two_stage);
        assert_eq!(actual.overlap, before.overlap);
        assert_eq!(actual.video_policy, before.video_policy);
        assert_eq!(actual.association_metric, before.association_metric);
        assert_eq!(actual.diagnostics, before.diagnostics);
        assert_eq!(actual.associations, before.associations);
        assert_eq!(actual.last_timestamp_s, before.last_timestamp_s);
        assert_eq!(actual.next_id, before.next_id);
        assert_eq!(actual.tracks.len(), before.tracks.len());
        for (a, b) in actual.tracks.iter().zip(&before.tracks) {
            assert_eq!(a.last_box, b.last_box);
            assert_eq!(a.color, b.color);
            assert_eq!(
                (
                    a.id,
                    a.class_id,
                    a.confidence,
                    a.created_s,
                    a.last_seen_s,
                    a.hits,
                    a.observed
                ),
                (
                    b.id,
                    b.class_id,
                    b.confidence,
                    b.created_s,
                    b.last_seen_s,
                    b.hits,
                    b.observed
                )
            );
            assert_eq!(a.filter.x(), b.filter.x());
            assert_eq!(a.filter.p(), b.filter.p());
            assert_eq!(a.filter.f(), b.filter.f());
            assert_eq!(a.filter.q(), b.filter.q());
            assert_eq!(a.filter.h(), b.filter.h());
            assert_eq!(a.filter.r(), b.filter.r());
            assert_eq!(a.filter.x_prior(), b.filter.x_prior());
            assert_eq!(a.filter.p_prior(), b.filter.p_prior());
            assert_eq!(a.filter.x_post(), b.filter.x_post());
            assert_eq!(a.filter.p_post(), b.filter.p_post());
            assert_eq!(a.filter.y(), b.filter.y());
            assert_eq!(a.filter.s(), b.filter.s());
            assert_eq!(a.filter.k(), b.filter.k());
            assert_eq!(a.filter.log_likelihood(), b.filter.log_likelihood());
            assert_eq!(a.filter.mahalanobis(), b.filter.mahalanobis());
        }
    }

    fn assign(raw: &[Vec<Option<f64>>]) -> Vec<Option<usize>> {
        assign_metric(raw, AssociationMetric::Mahalanobis)
    }

    fn assign_metric(
        raw: &[Vec<Option<f64>>],
        association_metric: AssociationMetric,
    ) -> Vec<Option<usize>> {
        let rows = raw.len();
        let detections = raw.first().map_or(0, Vec::len);
        let columns = detections + rows;
        let mut costs = vec![f64::NAN; rows * columns];
        for (row, values) in raw.iter().enumerate() {
            for (col, &value) in values.iter().enumerate() {
                if let Some(value) = value {
                    costs[row * columns + col] = value;
                }
            }
        }
        assign_with_metric(&mut costs, rows, detections, association_metric).unwrap()
    }

    fn brute_force(raw: &[Vec<Option<f64>>]) -> (usize, f64) {
        fn visit(
            raw: &[Vec<Option<f64>>],
            row: usize,
            used: &mut [bool],
            count: usize,
            cost: f64,
            best: &mut (usize, f64),
        ) {
            if row == raw.len() {
                if count > best.0 || (count == best.0 && cost < best.1) {
                    *best = (count, cost);
                }
                return;
            }
            visit(raw, row + 1, used, count, cost, best);
            for col in 0..used.len() {
                if let Some(value) = raw[row][col] {
                    if !used[col] {
                        used[col] = true;
                        visit(raw, row + 1, used, count + 1, cost + value, best);
                        used[col] = false;
                    }
                }
            }
        }
        let mut best = (0, f64::INFINITY);
        let mut used = vec![false; raw.first().map_or(0, Vec::len)];
        visit(raw, 0, &mut used, 0, 0.0, &mut best);
        best
    }

    #[test]
    fn assignment_maximizes_valid_cardinality_before_distance() {
        let raw = vec![vec![Some(1.0), Some(2.0)], vec![Some(1.1), None]];
        // Greedy would take row0->col0 and lose the second valid match.
        assert_eq!(assign(&raw), vec![Some(1), Some(0)]);
        assert_eq!(
            assign(&[vec![Some(1.0)], vec![Some(0.5)]]),
            vec![None, Some(0)]
        );
    }

    #[test]
    fn rectangular_assignment_matches_brute_force_on_small_cases() {
        for rows in 1..=4 {
            for columns in 0..=4 {
                for seed in 0..20 {
                    let raw: Vec<Vec<_>> = (0..rows)
                        .map(|row| {
                            (0..columns)
                                .map(|col| {
                                    let value = row * 17 + col * 13 + seed * 7 + row * col * 3;
                                    if value % 4 == 0 {
                                        None
                                    } else {
                                        Some((value % 11) as f64 / 3.0)
                                    }
                                })
                                .collect()
                        })
                        .collect();
                    let result = assign(&raw);
                    let count = result.iter().filter(|value| value.is_some()).count();
                    let cost: f64 = result
                        .iter()
                        .enumerate()
                        .filter_map(|(row, &col)| col.map(|col| raw[row][col].unwrap()))
                        .sum();
                    let best = brute_force(&raw);
                    assert_eq!(count, best.0, "rows={rows}, columns={columns}, seed={seed}");
                    assert!(
                        (cost - best.1).abs() < 1e-12,
                        "cost={cost}, best={best:?}, rows={rows}, columns={columns}, seed={seed}"
                    );
                    for (index, col) in result.iter().enumerate() {
                        if col.is_some() {
                            assert!(!result[..index].contains(col));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn gaussian_signed_costs_use_one_global_shift_and_preserve_cardinality() {
        let metric = AssociationMetric::GaussianLikelihood;
        // A per-row shift would turn both costs into zero and prefer row 0.
        assert_eq!(
            assign_metric(&[vec![Some(-2.0)], vec![Some(-10.0)]], metric),
            vec![None, Some(0)]
        );
        // Two valid matches still outrank a cheaper single match.
        assert_eq!(
            assign_metric(
                &[vec![Some(-100.0), Some(20.0)], vec![Some(30.0), None]],
                metric,
            ),
            vec![Some(1), Some(0)]
        );
        assert_eq!(
            assign_metric(&[vec![None], vec![None]], metric),
            vec![None, None]
        );
        // Subtracting the minimum before scaling would overflow here.
        assert_eq!(
            assign_metric(
                &[
                    vec![Some(f64::MAX), Some(-f64::MAX)],
                    vec![Some(-f64::MAX), Some(f64::MAX)],
                ],
                metric,
            ),
            vec![Some(1), Some(0)]
        );
        for invalid in [f64::INFINITY, f64::NEG_INFINITY] {
            let mut costs = [invalid, f64::NAN];
            assert!(assign_with_metric(&mut costs, 1, 1, metric).is_err());
        }
    }

    #[test]
    fn gaussian_signed_assignment_matches_brute_force_on_small_cases() {
        for rows in 1..=4 {
            for columns in 0..=4 {
                for seed in 0..20 {
                    let raw: Vec<Vec<_>> = (0..rows)
                        .map(|row| {
                            (0..columns)
                                .map(|col| {
                                    let value = row * 17 + col * 13 + seed * 7 + row * col * 3;
                                    if value % 4 == 0 {
                                        None
                                    } else {
                                        Some((value % 29) as f64 / 3.0 - 5.0)
                                    }
                                })
                                .collect()
                        })
                        .collect();
                    let result = assign_metric(&raw, AssociationMetric::GaussianLikelihood);
                    let count = result.iter().flatten().count();
                    let cost: f64 = result
                        .iter()
                        .enumerate()
                        .filter_map(|(row, &col)| col.map(|col| raw[row][col].unwrap()))
                        .sum();
                    let best = brute_force(&raw);
                    assert_eq!(count, best.0, "rows={rows}, columns={columns}, seed={seed}");
                    assert!(
                        (cost - best.1).abs() < 1e-12,
                        "cost={cost}, best={best:?}, rows={rows}, columns={columns}, seed={seed}"
                    );
                    for (index, col) in result.iter().enumerate() {
                        if col.is_some() {
                            assert!(!result[..index].contains(col));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn explicit_mahalanobis_matches_existing_constructors_exactly() {
        for two_stage in [false, true] {
            let config = TrackerConfig {
                max_age_s: 0.25,
                min_hits: 1,
                ..TrackerConfig::default()
            };
            let (mut implicit, mut explicit) = if two_stage {
                (
                    MultiObjectTracker::with_two_stage(config.clone(), TwoStageConfig::default())
                        .unwrap(),
                    MultiObjectTracker::with_two_stage_and_association_metric(
                        config,
                        TwoStageConfig::default(),
                        AssociationMetric::Mahalanobis,
                    )
                    .unwrap(),
                )
            } else {
                (
                    MultiObjectTracker::new(config.clone()).unwrap(),
                    MultiObjectTracker::with_association_metric(
                        config,
                        AssociationMetric::Mahalanobis,
                    )
                    .unwrap(),
                )
            };
            for (timestamp, detections) in [
                (0.0, vec![box_at(0.0), box_at(100.0)]),
                (0.1, vec![box_at(100.1), scored(0.1, 0.3)]),
                (0.2, vec![]),
                (0.5, vec![]),
                (0.6, vec![box_at(0.6), box_at(100.6)]),
            ] {
                assert_eq!(
                    implicit.update(timestamp, &detections).unwrap(),
                    explicit.update(timestamp, &detections).unwrap(),
                );
                assert_unchanged(&implicit, &explicit);
            }
            assert_eq!(
                implicit.association_metric(),
                AssociationMetric::Mahalanobis
            );
        }
    }

    #[test]
    fn gaussian_likelihood_prevents_a_diffuse_prediction_from_taking_fresh_evidence() {
        for two_stage in [false, true] {
            let mut observed_ids = Vec::new();
            for metric in [
                AssociationMetric::Mahalanobis,
                AssociationMetric::GaussianLikelihood,
            ] {
                let mut tracker = if two_stage {
                    MultiObjectTracker::with_two_stage_and_association_metric(
                        TrackerConfig::default(),
                        TwoStageConfig::default(),
                        metric,
                    )
                    .unwrap()
                } else {
                    MultiObjectTracker::with_association_metric(TrackerConfig::default(), metric)
                        .unwrap()
                };
                tracker.update(0.0, &[box_at(3.0), box_at(0.0)]).unwrap();
                for step in 1..9 {
                    let output = tracker.update(step as f64 * 0.1, &[box_at(0.0)]).unwrap();
                    assert_eq!(output.iter().find(|track| track.observed).unwrap().id, 2);
                }
                // ID 1 has had no observations since birth. Its expanding
                // uncertainty gives a smaller NIS even though ID 2's predicted
                // center is closer to this small movement of the visible object.
                let output = tracker.update(0.9, &[box_at(1.0)]).unwrap();
                observed_ids.push(output.iter().find(|track| track.observed).unwrap().id);
            }
            assert_eq!(observed_ids, vec![1, 2]);
        }
    }

    #[test]
    fn gaussian_likelihood_can_prefer_a_fresh_track_when_an_old_object_really_returns() {
        let mut observed_ids = Vec::new();
        for metric in [
            AssociationMetric::Mahalanobis,
            AssociationMetric::GaussianLikelihood,
        ] {
            let mut tracker =
                MultiObjectTracker::with_association_metric(TrackerConfig::default(), metric)
                    .unwrap();
            tracker.update(0.0, &[box_at(3.0), box_at(0.0)]).unwrap();
            for step in 1..9 {
                tracker.update(step as f64 * 0.1, &[box_at(0.0)]).unwrap();
            }
            // These observations are genuinely ambiguous. If the hidden object
            // reappears at its old location, NIS gets the intended ID here while
            // the likelihood penalty still favors the fresh ID. Retain this
            // counterexample: the opt-in metric is not physical re-identification.
            let output = tracker.update(0.9, &[box_at(3.0)]).unwrap();
            observed_ids.push(output.iter().find(|track| track.observed).unwrap().id);
        }
        assert_eq!(observed_ids, vec![1, 2]);
    }

    #[test]
    fn gaussian_negative_cost_frames_remain_atomic_and_reset_keeps_metric() {
        let mut tracker = MultiObjectTracker::with_association_metric(
            TrackerConfig {
                measurement_variance: 0.01,
                ..TrackerConfig::default()
            },
            AssociationMetric::GaussianLikelihood,
        )
        .unwrap();
        tracker.update(0.0, &[box_at(0.0)]).unwrap();
        assert_eq!(tracker.update(0.01, &[box_at(0.0)]).unwrap()[0].id, 1);
        let before = tracker.clone();
        assert!(matches!(
            tracker.update(0.02, &[detection(1e200, 0.0, 1e190, 20.0, Some(1))]),
            Err(TrackingError::Numerical(_))
        ));
        assert_unchanged(&tracker, &before);
        assert_eq!(tracker.update(0.02, &[box_at(0.0)]).unwrap()[0].hits, 3);
        tracker.reset();
        assert_eq!(
            tracker.association_metric(),
            AssociationMetric::GaussianLikelihood
        );
        assert_eq!(tracker.update(0.0, &[box_at(0.0)]).unwrap()[0].id, 1);
    }

    #[test]
    fn reordered_detections_and_short_occlusion_preserve_ids() {
        let mut tracker = MultiObjectTracker::new(TrackerConfig::default()).unwrap();
        let first = tracker.update(0.0, &[box_at(0.0), box_at(100.0)]).unwrap();
        assert_eq!(first.iter().map(|t| t.id).collect::<Vec<_>>(), vec![1, 2]);
        assert!(first
            .iter()
            .all(|t| t.observed && !t.confirmed && t.hits == 1));
        let second = tracker.update(0.1, &[box_at(100.2), box_at(0.2)]).unwrap();
        assert_eq!(second.len(), 2);
        assert!(second
            .iter()
            .all(|t| t.confirmed && t.hits == 2 && t.observed));
        assert!(second[0].bbox.x_max < 50.0 && second[1].bbox.x_min > 50.0);
        let missing = tracker.update(0.2, &[box_at(100.4)]).unwrap();
        assert!(!missing[0].observed);
        assert_eq!(missing[0].hits, 2);
        assert_eq!(missing[0].last_seen_s, 0.1);
        assert_eq!(missing[0].age_s, 0.2);
        assert!(missing[0].velocity_x > 0.0);
        assert!(missing[1].observed);
        let returned = tracker.update(0.3, &[box_at(0.6), box_at(100.6)]).unwrap();
        assert_eq!(returned.len(), 2);
        assert_eq!(
            (returned[0].id, returned[0].hits, returned[0].observed),
            (1, 3, true)
        );
    }

    #[test]
    fn expiry_is_strict_and_reset_starts_a_new_id_session() {
        let mut tracker = MultiObjectTracker::new(TrackerConfig {
            max_age_s: 0.5,
            ..TrackerConfig::default()
        })
        .unwrap();
        tracker.update(0.0, &[box_at(0.0)]).unwrap();
        assert_eq!(tracker.update(0.5, &[]).unwrap()[0].id, 1);
        let reborn = tracker.update(0.5001, &[box_at(0.0)]).unwrap();
        assert_eq!(reborn.len(), 1);
        assert_eq!((reborn[0].id, reborn[0].hits, reborn[0].age_s), (2, 1, 0.0));
        assert!(tracker.update(2.0, &[]).unwrap().is_empty());
        tracker.reset();
        assert_eq!(tracker.update(0.0, &[box_at(0.0)]).unwrap()[0].id, 1);
    }

    #[test]
    fn class_gate_and_unknown_class_have_explicit_behavior() {
        let mut tracker = MultiObjectTracker::new(TrackerConfig::default()).unwrap();
        let unknown = detection(0.0, 0.0, 10.0, 20.0, None);
        tracker.update(0.0, &[unknown]).unwrap();
        let known = detection(0.0, 0.0, 10.0, 20.0, Some(7));
        let result = tracker.update(0.1, &[known]).unwrap();
        assert_eq!(
            (result.len(), result[0].id, result[0].class_id),
            (1, 1, Some(7))
        );
        let result = tracker.update(0.2, &[unknown]).unwrap();
        assert_eq!(
            (result.len(), result[0].id, result[0].class_id),
            (1, 1, Some(7))
        );
        let other = detection(0.0, 0.0, 10.0, 20.0, Some(8));
        let result = tracker.update(0.3, &[other]).unwrap();
        assert_eq!(result.len(), 2);
        assert!(!result[0].observed);
        assert_eq!(
            (result[1].id, result[1].class_id, result[1].observed),
            (2, Some(8), true)
        );
    }

    #[test]
    fn gating_includes_box_size_and_confidence_does_not_change_covariance() {
        let mut tracker = MultiObjectTracker::new(TrackerConfig::default()).unwrap();
        tracker.update(0.0, &[box_at(0.0)]).unwrap();
        let enlarged = detection(0.0, 0.0, 100.0, 20.0, Some(1));
        let result = tracker.update(0.1, &[enlarged]).unwrap();
        assert_eq!(result.len(), 2);
        assert!(!result[0].observed);
        assert_eq!(result[1].id, 2);

        let mut a = MultiObjectTracker::new(TrackerConfig::default()).unwrap();
        let mut b = a.clone();
        a.update(0.0, &[box_at(0.0)]).unwrap();
        b.update(0.0, &[box_at(0.0)]).unwrap();
        let high = box_at(1.0);
        let low = Detection {
            confidence: 0.01,
            ..high
        };
        let high_result = a.update(0.1, &[high]).unwrap();
        let low_result = b.update(0.1, &[low]).unwrap();
        assert_eq!(high_result[0].bbox, low_result[0].bbox);
        assert_eq!(a.tracks[0].filter.p(), b.tracks[0].filter.p());
        assert_eq!(low_result[0].confidence, 0.01);
    }

    #[test]
    fn cached_projection_matches_full_native_innovation() {
        let config = TrackerConfig::default();
        let mut filter =
            birth_filter(&DVector::from_vec(vec![1.0, 2.0, 10.0, 20.0]), &config).unwrap();
        let mut p = DMatrix::identity(6, 6) * 2.0;
        p[(0, 2)] = 0.4;
        p[(2, 0)] = 0.4;
        p[(0, 4)] = 0.2;
        p[(4, 0)] = 0.2;
        filter.reset(filter.x().clone(), p).unwrap();
        let projection = Projection::new(&filter, AssociationMetric::Mahalanobis).unwrap();
        let gaussian = Projection::new(&filter, AssociationMetric::GaussianLikelihood).unwrap();
        for z in [vec![3.0, 1.0, 11.0, 19.0], vec![0.0, 4.0, 9.0, 21.0]] {
            let z = DVector::from_vec(z);
            let expected = filter.innovation(&z).unwrap();
            let distance = projection.distance(&z).unwrap();
            assert!((distance - expected.mahalanobis_squared).abs() < 1e-13);
            assert_eq!(projection.association_cost(distance).unwrap(), distance);
            let expected_cost =
                -2.0 * expected.log_likelihood - 4.0 * (2.0 * std::f64::consts::PI).ln();
            assert!((gaussian.association_cost(distance).unwrap() - expected_cost).abs() < 1e-13);
        }
    }

    #[test]
    fn gaussian_log_determinant_stays_finite_when_determinant_would_underflow_or_overflow() {
        for variance in [1e-200, 0.01, 4.0, 1e200] {
            let config = TrackerConfig {
                measurement_variance: variance,
                ..TrackerConfig::default()
            };
            let filter =
                birth_filter(&DVector::from_vec(vec![1.0, 2.0, 10.0, 20.0]), &config).unwrap();
            let projection =
                Projection::new(&filter, AssociationMetric::GaussianLikelihood).unwrap();
            let expected = 4.0 * (2.0 * variance).ln();
            assert!((projection.log_determinant.unwrap() - expected).abs() < 1e-11);
        }
        let artificial_overflow = Projection {
            mean: DVector::zeros(4),
            lower: DMatrix::identity(4, 4),
            log_determinant: Some(f64::MAX),
        };
        assert!(artificial_overflow.association_cost(f64::MAX).is_err());
    }

    #[test]
    fn invalid_input_preserves_frame_state_and_expiry_decisions() {
        let mut tracker = MultiObjectTracker::new(TrackerConfig {
            max_age_s: 0.25,
            ..TrackerConfig::default()
        })
        .unwrap();
        tracker.update(1.0, &[box_at(0.0)]).unwrap();
        let before = tracker.clone();
        for timestamp in [-1.0, f64::NAN, f64::INFINITY, 1.0, 0.5] {
            assert!(tracker.update(timestamp, &[]).is_err());
            assert_unchanged(&tracker, &before);
        }
        let mut invalid = vec![
            detection(0.0, 0.0, 0.0, 20.0, None),
            detection(0.0, 0.0, -1.0, 20.0, None),
            detection(f64::NAN, 0.0, 10.0, 20.0, None),
            Detection {
                bbox: BoundingBox {
                    x_min: -f64::MAX,
                    x_max: f64::MAX,
                    y_min: 0.0,
                    y_max: 1.0,
                },
                confidence: 0.5,
                class_id: None,
            },
        ];
        for confidence in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
            invalid.push(Detection {
                confidence,
                ..box_at(0.0)
            });
        }
        for value in invalid {
            // This timestamp would expire the track if the failed frame committed.
            assert!(tracker.update(2.0, &[value]).is_err());
            assert_unchanged(&tracker, &before);
        }
        assert_eq!(tracker.update(1.1, &[box_at(0.1)]).unwrap()[0].id, 1);
    }

    #[test]
    fn capacity_failure_after_association_does_not_commit_updates_or_ids() {
        let mut tracker = MultiObjectTracker::new(TrackerConfig {
            max_tracks: 1,
            max_detections: 2,
            ..TrackerConfig::default()
        })
        .unwrap();
        tracker.update(0.0, &[box_at(0.0)]).unwrap();
        let before = tracker.clone();
        assert!(matches!(
            tracker.update(0.1, &[box_at(0.1), box_at(100.0)]),
            Err(TrackingError::CapacityExceeded { kind: "tracks", .. })
        ));
        assert_unchanged(&tracker, &before);
        assert!(matches!(
            tracker.update(0.1, &[box_at(0.0); 3]),
            Err(TrackingError::CapacityExceeded {
                kind: "detections",
                ..
            })
        ));
        assert_unchanged(&tracker, &before);
        let result = tracker.update(0.1, &[box_at(0.1)]).unwrap();
        assert_eq!((result[0].id, result[0].hits), (1, 2));
    }

    #[test]
    fn numerical_and_counter_overflows_are_whole_frame_atomic() {
        let mut tracker = MultiObjectTracker::new(TrackerConfig {
            max_age_s: f64::MAX,
            ..TrackerConfig::default()
        })
        .unwrap();
        tracker.update(0.0, &[box_at(0.0)]).unwrap();
        let before = tracker.clone();
        assert!(matches!(
            tracker.update(1e110, &[box_at(0.0)]),
            Err(TrackingError::Numerical(_))
        ));
        assert_unchanged(&tracker, &before);

        tracker.next_id = u64::MAX;
        let before = tracker.clone();
        assert_eq!(
            tracker.update(0.1, &[box_at(0.1), box_at(100.0)]),
            Err(TrackingError::IdExhausted)
        );
        assert_unchanged(&tracker, &before);
        tracker.tracks[0].hits = usize::MAX;
        let before = tracker.clone();
        assert!(matches!(
            tracker.update(0.1, &[box_at(0.1)]),
            Err(TrackingError::CounterOverflow(_))
        ));
        assert_unchanged(&tracker, &before);
    }

    #[test]
    fn independent_size_filters_keep_boxes_positive() {
        let mut tracker = MultiObjectTracker::new(TrackerConfig {
            max_mahalanobis_squared: 1e12,
            ..TrackerConfig::default()
        })
        .unwrap();
        for step in 0..100 {
            let width = 0.01 + ((step * 7) % 31) as f64;
            let height = 0.02 + ((step * 11) % 43) as f64;
            let result = tracker
                .update(
                    step as f64 * 0.05,
                    &[detection(0.0, 0.0, width, height, None)],
                )
                .unwrap();
            assert_eq!(result.len(), 1);
            assert_eq!(result[0].id, 1);
            assert!(result[0].bbox.x_max > result[0].bbox.x_min);
            assert!(result[0].bbox.y_max > result[0].bbox.y_min);
            assert_eq!(result[0].velocity_x, 0.0);
            assert_eq!(result[0].velocity_y, 0.0);
        }
    }

    fn scored(cx: f64, confidence: f64) -> Detection {
        Detection {
            confidence,
            ..box_at(cx)
        }
    }

    fn two_stage(config: TrackerConfig) -> MultiObjectTracker {
        MultiObjectTracker::with_two_stage(
            config,
            TwoStageConfig {
                max_lost_age_s: 1.0,
                ..TwoStageConfig::default()
            },
        )
        .unwrap()
    }

    const DARK: Option<[u8; 3]> = Some([0; 3]);
    const LIGHT: Option<[u8; 3]> = Some([255; 3]);
    const METRICS: [AssociationMetric; 2] = [
        AssociationMetric::Mahalanobis,
        AssociationMetric::GaussianLikelihood,
    ];

    #[test]
    fn appearance_cannot_bypass_lost_track_gates() {
        let mut tracker = MultiObjectTracker::with_two_stage(
            TrackerConfig {
                min_hits: 1,
                max_age_s: 0.125,
                max_mahalanobis_squared: 2.0,
                ..TrackerConfig::default()
            },
            TwoStageConfig {
                min_reactivation_iou: 0.5,
                ..TwoStageConfig::default()
            },
        )
        .unwrap();
        tracker
            .update_with_appearance(0.0, &[box_at(0.0)], &[DARK])
            .unwrap();
        // Each candidate fails exactly one gate despite identical color.
        for candidate in [
            Detection {
                class_id: Some(2),
                ..box_at(0.0)
            },
            box_at(4.0),                              // IoU 6/14, center NIS below 2
            detection(0.0, 0.0, 16.0, 20.0, Some(1)), // IoU 10/16, size NIS 4
        ] {
            let mut trial = tracker.clone();
            trial
                .update_with_appearance(0.25, &[candidate], &[DARK])
                .unwrap();
            assert_eq!(trial.associations()[0].track_id, 2);
            assert_eq!(trial.lost_tracks().unwrap()[0].id, 1);
        }
        // A color penalty greater than the gate must not prevent reactivation.
        tracker
            .update_with_appearance(0.25, &[box_at(0.0)], &[LIGHT])
            .unwrap();
        assert_eq!(tracker.diagnostics().reactivated_track_ids, [1]);
    }

    #[test]
    fn appearance_preserves_cardinality_before_cost() {
        for metric in METRICS {
            let mut tracker = MultiObjectTracker::with_association_metric(
                TrackerConfig {
                    max_mahalanobis_squared: 1.0,
                    ..TrackerConfig::default()
                },
                metric,
            )
            .unwrap();
            let unknown = Detection {
                class_id: None,
                ..box_at(0.0)
            };
            let other = Detection {
                class_id: Some(2),
                ..box_at(2.0)
            };
            tracker
                .update_with_appearance(0.0, &[unknown, box_at(2.0)], &[DARK, LIGHT])
                .unwrap();
            // A perfect match for track 1 at row 0 would strand track 2.
            tracker
                .update_with_appearance(0.1, &[box_at(0.0), other], &[DARK, LIGHT])
                .unwrap();
            assert_eq!(tracker.associations()[0].track_id, 2);
            assert_eq!(tracker.associations()[1].track_id, 1);
        }
    }

    #[test]
    fn appearance_uses_strong_evidence_only_and_clears_on_reset() {
        for metric in METRICS {
            let mut tracker = MultiObjectTracker::with_two_stage_and_association_metric(
                TrackerConfig {
                    min_hits: 1,
                    ..TrackerConfig::default()
                },
                TwoStageConfig::default(),
                metric,
            )
            .unwrap();
            let pair = [box_at(0.0), box_at(2.0)];
            tracker
                .update_with_appearance(0.0, &pair, &[DARK, LIGHT])
                .unwrap();
            let mut strong = tracker.clone();
            strong
                .update_with_appearance(0.1, &pair, &[LIGHT, DARK])
                .unwrap();
            assert_eq!(strong.associations()[0].track_id, 2);

            // Weak, conflicting evidence must affect neither IDs nor templates.
            let weak = [scored(0.0, 0.3), scored(2.0, 0.3)];
            let mut ordinary = tracker.clone();
            ordinary.update(0.1, &weak).unwrap();
            tracker
                .update_with_appearance(0.1, &weak, &[LIGHT, DARK])
                .unwrap();
            assert_unchanged(&tracker, &ordinary);
            ordinary.update(0.2, &pair).unwrap();
            tracker
                .update_with_appearance(0.2, &pair, &[None, None])
                .unwrap();
            assert_unchanged(&tracker, &ordinary);
            assert_eq!(tracker.tracks[0].color, Some([0.0; 3]));
            tracker.reset();
            tracker.update(0.0, &pair).unwrap();
            assert_eq!(tracker.tracks[0].id, 1);
            assert!(tracker.tracks.iter().all(|t| t.color.is_none()));
        }
    }

    #[test]
    fn appearance_rolls_back_invalid_lengths_and_late_capacity_failures() {
        let mut tracker = two_stage(TrackerConfig {
            max_tracks: 1,
            ..TrackerConfig::default()
        });
        tracker
            .update_with_appearance(0.0, &[box_at(0.0)], &[DARK])
            .unwrap();
        let before = tracker.clone();
        for samples in [&[][..], &[DARK, LIGHT][..]] {
            assert!(matches!(
                tracker.update_with_appearance(0.1, &[box_at(1.0)], samples),
                Err(TrackingError::InvalidInput(_))
            ));
            assert_unchanged(&tracker, &before);
        }
        // The first row updates the template before the second birth overflows.
        assert!(matches!(
            tracker.update_with_appearance(0.1, &[box_at(1.0), box_at(500.0)], &[LIGHT, DARK]),
            Err(TrackingError::CapacityExceeded { kind: "tracks", .. })
        ));
        assert_unchanged(&tracker, &before);
        tracker
            .update_with_appearance(0.1, &[box_at(1.0)], &[LIGHT])
            .unwrap();
        assert_eq!(tracker.tracks[0].color, Some([51.0; 3]));
    }

    #[test]
    fn two_stage_threshold_boundaries_and_birth_suppression() {
        let mut tracker = two_stage(TrackerConfig {
            min_hits: 1,
            ..TrackerConfig::default()
        });
        let first = tracker
            .update(
                0.0,
                &[
                    scored(0.0, 0.099),
                    scored(100.0, 0.1),
                    scored(200.0, 0.599),
                    scored(300.0, 0.6),
                    scored(400.0, 0.699),
                    scored(500.0, 0.7),
                ],
            )
            .unwrap();
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].bbox.x_min, 495.0);
        assert_eq!(tracker.diagnostics().ignored_detections, 1);
        assert_eq!(tracker.diagnostics().suppressed_births, 5);
        assert_eq!(tracker.diagnostics().new_track_ids, [1]);

        tracker.update(0.125, &[scored(500.0, 0.6)]).unwrap();
        assert_eq!(tracker.diagnostics().high_confidence_matches, 1);
        tracker.update(0.25, &[scored(500.0, 0.1)]).unwrap();
        assert_eq!(tracker.diagnostics().low_confidence_matches, 1);
        let prediction = tracker.update(0.375, &[scored(500.0, 0.099)]).unwrap();
        assert!(!prediction[0].observed);
        assert_eq!(prediction[0].hits, 3);
        assert_eq!(tracker.diagnostics().ignored_detections, 1);
    }

    #[test]
    fn high_confidence_matches_take_precedence_over_closer_low_boxes() {
        let mut tracker = two_stage(TrackerConfig {
            min_hits: 1,
            ..TrackerConfig::default()
        });
        tracker.update(0.0, &[scored(0.0, 0.9)]).unwrap();
        let result = tracker
            .update(0.125, &[scored(0.0, 0.3), scored(3.0, 0.9)])
            .unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].confidence, 0.9);
        assert!(result[0].bbox.x_min > -5.0);
        assert_eq!(tracker.diagnostics().high_confidence_matches, 1);
        assert_eq!(tracker.diagnostics().low_confidence_matches, 0);
        assert_eq!(tracker.diagnostics().suppressed_births, 1);
    }

    #[test]
    fn low_confidence_keeps_confirmed_tracks_but_cannot_confirm_tentative_tracks() {
        let mut tracker = two_stage(TrackerConfig {
            max_age_s: 0.25,
            ..TrackerConfig::default()
        });
        tracker.update(0.0, &[scored(0.0, 0.9)]).unwrap();
        let tentative = tracker.update(0.125, &[scored(0.0, 0.3)]).unwrap();
        assert_eq!(tentative[0].hits, 1);
        assert!(!tentative[0].observed);
        assert!(!tentative[0].confirmed);
        let confirmed = tracker.update(0.25, &[scored(0.0, 0.6)]).unwrap();
        assert_eq!(confirmed[0].hits, 2);
        assert!(confirmed[0].confirmed);
        let recovered = tracker.update(0.375, &[scored(0.0, 0.3)]).unwrap();
        assert_eq!(recovered[0].id, 1);
        assert_eq!(recovered[0].hits, 3);
        assert_eq!(tracker.diagnostics().low_confidence_matches, 1);
    }

    #[test]
    fn confirmed_lost_tracks_hide_and_reactivate_only_with_high_confidence() {
        let mut tracker = two_stage(TrackerConfig {
            min_hits: 1,
            max_age_s: 0.25,
            ..TrackerConfig::default()
        });
        tracker.update(0.0, &[scored(0.0, 0.9)]).unwrap();
        assert_eq!(tracker.update(0.25, &[]).unwrap().len(), 1);
        assert!(tracker.update(0.5, &[]).unwrap().is_empty());
        let lost = tracker.lost_tracks().unwrap();
        assert_eq!(lost.len(), 1);
        assert_eq!(lost[0].id, 1);
        assert!(!lost[0].observed);
        assert_eq!(tracker.lost_tracks().unwrap(), lost);
        assert_eq!(tracker.diagnostics().lost_track_ids, [1]);
        assert!(tracker
            .update(0.625, &[scored(0.0, 0.3)])
            .unwrap()
            .is_empty());
        assert_eq!(tracker.diagnostics().low_confidence_matches, 0);
        let recovered = tracker.update(1.0, &[scored(0.0, 0.6)]).unwrap();
        assert_eq!(recovered.len(), 1);
        assert_eq!(recovered[0].id, 1);
        assert!(recovered[0].observed);
        assert_eq!(tracker.diagnostics().reactivated_track_ids, [1]);
        assert_eq!(tracker.diagnostics().high_confidence_matches, 1);
        assert!(tracker.lost_tracks().unwrap().is_empty());
    }

    #[test]
    fn expired_and_unconfirmed_tracks_do_not_reactivate() {
        for min_hits in [1, 2] {
            let mut tracker = two_stage(TrackerConfig {
                min_hits,
                max_age_s: 0.25,
                ..TrackerConfig::default()
            });
            tracker.update(0.0, &[box_at(0.0)]).unwrap();
            let expiry = if min_hits == 1 { 1.125 } else { 0.375 };
            let result = tracker.update(expiry, &[box_at(0.0)]).unwrap();
            assert_eq!(result[0].id, 2);
            assert_eq!(tracker.diagnostics().expired_track_ids, [1]);
            assert!(tracker.diagnostics().reactivated_track_ids.is_empty());
            assert!(tracker.lost_tracks().unwrap().is_empty());
        }
    }

    #[test]
    fn active_tracks_have_priority_over_lost_tracks_for_shared_high_evidence() {
        let mut tracker = two_stage(TrackerConfig {
            min_hits: 1,
            max_age_s: 0.125,
            ..TrackerConfig::default()
        });
        tracker.update(0.0, &[box_at(0.0), box_at(2.0)]).unwrap();
        let frame = tracker.update(0.125, &[box_at(2.0)]).unwrap();
        assert!(frame[1].observed);
        let result = tracker.update(0.25, &[box_at(0.0)]).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].id, 2);
        assert!(result[0].observed);
        assert_eq!(tracker.lost_tracks().unwrap()[0].id, 1);
        assert!(tracker.diagnostics().reactivated_track_ids.is_empty());
    }

    #[test]
    fn reactivation_requires_class_iou_and_motion_gates() {
        for gate in ["class", "iou", "motion"] {
            let config = TrackerConfig {
                min_hits: 1,
                max_age_s: 0.125,
                max_mahalanobis_squared: if gate == "motion" { 0.001 } else { 16.0 },
                ..TrackerConfig::default()
            };
            let mut tracker = MultiObjectTracker::with_two_stage(
                config,
                TwoStageConfig {
                    min_reactivation_iou: if gate == "iou" { 0.8 } else { 0.1 },
                    ..TwoStageConfig::default()
                },
            )
            .unwrap();
            tracker.update(0.0, &[box_at(0.0)]).unwrap();
            let mut candidate = box_at(if gate == "class" { 0.0 } else { 3.0 });
            if gate == "class" {
                candidate.class_id = Some(2);
            }
            let result = tracker.update(0.25, &[candidate]).unwrap();
            assert_eq!(result[0].id, 2, "{gate} gate");
            assert_eq!(tracker.lost_tracks().unwrap()[0].id, 1, "{gate} gate");
            assert!(tracker.diagnostics().reactivated_track_ids.is_empty());
        }
    }

    #[test]
    fn retained_lost_tracks_share_capacity_and_failed_frames_preserve_diagnostics() {
        let mut tracker = two_stage(TrackerConfig {
            min_hits: 1,
            max_tracks: 1,
            max_age_s: 0.125,
            ..TrackerConfig::default()
        });
        tracker.update(0.0, &[box_at(0.0)]).unwrap();
        tracker.update(0.25, &[]).unwrap();
        let before = tracker.clone();
        let error = tracker.update(0.375, &[box_at(1000.0)]).unwrap_err();
        assert!(matches!(
            error,
            TrackingError::CapacityExceeded { kind: "tracks", .. }
        ));
        assert_unchanged(&tracker, &before);
        let mut invalid = scored(0.0, 0.0);
        invalid.bbox.x_min = f64::NAN;
        assert!(tracker.update(0.375, &[invalid]).is_err());
        assert_unchanged(&tracker, &before);
        assert_eq!(tracker.update(0.375, &[box_at(0.0)]).unwrap()[0].id, 1);
        tracker.reset();
        assert_eq!(tracker.diagnostics(), &AssociationDiagnostics::default());
        assert!(tracker.lost_tracks().unwrap().is_empty());
        assert!(tracker.two_stage_config().is_some());
        assert_eq!(tracker.update(0.0, &[box_at(0.0)]).unwrap()[0].id, 1);
    }

    #[test]
    fn numerical_failure_preserves_retained_lost_pool_and_allows_reactivation() {
        let mut tracker = MultiObjectTracker::with_two_stage(
            TrackerConfig {
                min_hits: 1,
                max_age_s: 0.125,
                ..TrackerConfig::default()
            },
            TwoStageConfig {
                max_lost_age_s: f64::MAX,
                ..TwoStageConfig::default()
            },
        )
        .unwrap();
        tracker.update(0.0, &[box_at(0.0)]).unwrap();
        assert!(tracker.update(0.25, &[]).unwrap().is_empty());
        let lost_before = tracker.lost_tracks().unwrap();
        assert_eq!(lost_before.len(), 1);
        assert_eq!(lost_before[0].id, 1);
        let before = tracker.clone();

        assert!(matches!(
            tracker.update(1e110, &[]),
            Err(TrackingError::Numerical(_))
        ));
        assert_unchanged(&tracker, &before);
        assert_eq!(tracker.lost_tracks().unwrap(), lost_before);

        let recovered = tracker.update(0.375, &[box_at(0.0)]).unwrap();
        assert_eq!(recovered.len(), 1);
        assert_eq!(recovered[0].id, 1);
        assert!(recovered[0].observed);
        assert_eq!(tracker.diagnostics().reactivated_track_ids, [1]);
        assert!(tracker.lost_tracks().unwrap().is_empty());
    }

    #[test]
    fn ignored_frames_still_obey_capacity_and_validate_every_detection() {
        let mut tracker = two_stage(TrackerConfig {
            max_detections: MAX_TRACKER_CAPACITY,
            ..TrackerConfig::default()
        });
        let mut detections = vec![scored(0.0, 0.0); MAX_TRACKER_CAPACITY];
        assert!(tracker.update(0.0, &detections).unwrap().is_empty());
        assert_eq!(
            tracker.diagnostics().ignored_detections,
            MAX_TRACKER_CAPACITY
        );
        assert_eq!(
            tracker.diagnostics().suppressed_births,
            MAX_TRACKER_CAPACITY
        );
        let before = tracker.clone();
        detections[MAX_TRACKER_CAPACITY - 1].bbox.x_min = f64::NAN;
        assert!(tracker.update(1.0, &detections).is_err());
        assert_unchanged(&tracker, &before);
        detections.push(scored(0.0, 0.0));
        assert!(matches!(
            tracker.update(1.0, &detections),
            Err(TrackingError::CapacityExceeded {
                kind: "detections",
                ..
            })
        ));
        assert_unchanged(&tracker, &before);
    }

    #[test]
    fn iou_handles_large_and_tiny_valid_boxes_without_area_overflow() {
        for size in [1e-200, 10.0, 1e200] {
            let a = BoundingBox {
                x_min: 0.0,
                y_min: 0.0,
                x_max: size,
                y_max: size,
            };
            let b = BoundingBox {
                x_min: size * 0.5,
                x_max: size * 1.5,
                ..a
            };
            assert_eq!(box_iou(a, a), 1.0);
            assert!((box_iou(a, b) - 1.0 / 3.0).abs() < 1e-12);
        }
    }

    #[test]
    fn two_stage_configuration_validation_and_equal_thresholds() {
        let config = TrackerConfig::default();
        for value in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
            for stage in [
                TwoStageConfig {
                    low_confidence_threshold: value,
                    ..TwoStageConfig::default()
                },
                TwoStageConfig {
                    high_confidence_threshold: value,
                    ..TwoStageConfig::default()
                },
                TwoStageConfig {
                    new_track_threshold: value,
                    ..TwoStageConfig::default()
                },
                TwoStageConfig {
                    min_reactivation_iou: value,
                    ..TwoStageConfig::default()
                },
            ] {
                assert!(MultiObjectTracker::with_two_stage(config.clone(), stage).is_err());
            }
        }
        for stage in [
            TwoStageConfig {
                low_confidence_threshold: 0.8,
                ..TwoStageConfig::default()
            },
            TwoStageConfig {
                high_confidence_threshold: 0.8,
                ..TwoStageConfig::default()
            },
            TwoStageConfig {
                max_lost_age_s: 0.5,
                ..TwoStageConfig::default()
            },
            TwoStageConfig {
                max_lost_age_s: f64::INFINITY,
                ..TwoStageConfig::default()
            },
            TwoStageConfig {
                max_lost_age_s: f64::NAN,
                ..TwoStageConfig::default()
            },
        ] {
            assert!(MultiObjectTracker::with_two_stage(config.clone(), stage).is_err());
        }
        let mut tracker = MultiObjectTracker::with_two_stage(
            config,
            TwoStageConfig {
                low_confidence_threshold: 0.5,
                high_confidence_threshold: 0.5,
                new_track_threshold: 0.5,
                max_lost_age_s: 1.0,
                ..TwoStageConfig::default()
            },
        )
        .unwrap();
        assert_eq!(tracker.update(0.0, &[scored(0.0, 0.5)]).unwrap()[0].id, 1);
        assert_eq!(tracker.update(0.125, &[scored(0.0, 0.5)]).unwrap()[0].id, 1);
        assert_eq!(tracker.diagnostics().high_confidence_matches, 1);
        assert_eq!(tracker.diagnostics().low_confidence_matches, 0);
    }

    #[test]
    fn invalid_configuration_is_rejected_before_allocation() {
        let mut configs = vec![
            TrackerConfig {
                max_tracks: 0,
                ..TrackerConfig::default()
            },
            TrackerConfig {
                max_tracks: MAX_TRACKER_CAPACITY + 1,
                ..TrackerConfig::default()
            },
            TrackerConfig {
                max_detections: 0,
                ..TrackerConfig::default()
            },
            TrackerConfig {
                max_detections: MAX_TRACKER_CAPACITY + 1,
                ..TrackerConfig::default()
            },
            TrackerConfig {
                min_hits: 0,
                ..TrackerConfig::default()
            },
            TrackerConfig {
                measurement_variance: 0.0,
                ..TrackerConfig::default()
            },
        ];
        for invalid in [-1.0, f64::NAN, f64::INFINITY] {
            configs.extend([
                TrackerConfig {
                    max_age_s: invalid,
                    ..TrackerConfig::default()
                },
                TrackerConfig {
                    max_mahalanobis_squared: invalid,
                    ..TrackerConfig::default()
                },
                TrackerConfig {
                    acceleration_spectral_density: invalid,
                    ..TrackerConfig::default()
                },
                TrackerConfig {
                    size_spectral_density: invalid,
                    ..TrackerConfig::default()
                },
                TrackerConfig {
                    measurement_variance: invalid,
                    ..TrackerConfig::default()
                },
                TrackerConfig {
                    initial_velocity_variance: invalid,
                    ..TrackerConfig::default()
                },
            ]);
        }
        for config in configs {
            assert!(MultiObjectTracker::new(config).is_err());
        }
    }
}

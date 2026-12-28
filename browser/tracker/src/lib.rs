//! Single-stream WebAssembly adapter for Covryn's Rust tracker.
//! Coordinates passed by the caller are in a consistent pixel space. The
//! default profile is native `for_video` at 416×416 and 10 processed frames
//! per second, matching the browser demo's 416-pixel reference scale.
//! Each module instance owns one tracker and bounded transfer buffers.

use covryn::tracking::{
    BoundingBox, Detection, MultiObjectTracker, OverlapConfig, TrackedObject, TrackerConfig,
    TrackingError, TwoStageConfig,
};
use std::cell::RefCell;

const CAPACITY: usize = 256;
const STRIDE: usize = 8;
const PRED_STRIDE: usize = 8;
const CONFIG_LEN: usize = 16;
type Rows = [[f64; STRIDE]; CAPACITY];
type PredRows = [[f64; PRED_STRIDE]; CAPACITY];
type ConfigRow = [f64; CONFIG_LEN];
type ColorRow = Option<[u8; 3]>;
type ParsedDetections = (Vec<Detection>, Vec<ColorRow>);

/// Profile codes written to config slot 0.
pub const PROFILE_VIDEO: f64 = 0.0;
pub const PROFILE_SHARED_MOTION: f64 = 1.0;
pub const PROFILE_DENSE: f64 = 2.0;
pub const PROFILE_UNSCORED: f64 = 3.0;
pub const PROFILE_LEGACY: f64 = 4.0;

const DEFAULT_WIDTH: u32 = 416;
const DEFAULT_HEIGHT: u32 = 416;
const DEFAULT_FPS: f64 = 10.0;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Profile {
    Video,
    SharedMotion,
    Dense,
    Unscored,
    Legacy,
}

#[derive(Clone, Copy, Debug)]
struct BrowserConfig {
    profile: Profile,
    width: u32,
    height: u32,
    fps: f64,
    max_age_s: Option<f64>,
    max_lost_age_s: Option<f64>,
    low_confidence_threshold: Option<f64>,
    high_confidence_threshold: Option<f64>,
    new_track_threshold: Option<f64>,
    min_reactivation_iou: Option<f64>,
    min_hits: Option<usize>,
    high_min_iou: Option<f64>,
    low_min_iou: Option<f64>,
    max_mahalanobis_squared: Option<f64>,
    measurement_variance: Option<f64>,
}

impl Default for BrowserConfig {
    fn default() -> Self {
        Self {
            profile: Profile::Video,
            width: DEFAULT_WIDTH,
            height: DEFAULT_HEIGHT,
            fps: DEFAULT_FPS,
            max_age_s: None,
            max_lost_age_s: None,
            low_confidence_threshold: None,
            high_confidence_threshold: None,
            new_track_threshold: None,
            min_reactivation_iou: None,
            min_hits: None,
            high_min_iou: None,
            low_min_iou: None,
            max_mahalanobis_squared: None,
            measurement_variance: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PredictedTrack {
    pub id: u64,
    pub bbox: BoundingBox,
    pub confirmed: bool,
    pub lost: bool,
    pub age_s: f64,
    pub frames_since_seen: u32,
}

struct BrowserTracker {
    inner: MultiObjectTracker,
    config: BrowserConfig,
    predictions_enabled: bool,
    miss_counts: Vec<(u64, u32)>,
    last_tracks: Vec<TrackedObject>,
    last_timestamp_s: Option<f64>,
    predictions: Vec<PredictedTrack>,
}

impl BrowserTracker {
    fn new() -> Self {
        let config = BrowserConfig::default();
        Self {
            inner: build_tracker(&config)
                .expect("default browser tracker configuration must be valid"),
            config,
            predictions_enabled: false,
            miss_counts: Vec::new(),
            last_tracks: Vec::new(),
            last_timestamp_s: None,
            predictions: Vec::new(),
        }
    }

    fn configure(
        &mut self,
        config: BrowserConfig,
        predictions_enabled: Option<bool>,
    ) -> Result<(), i32> {
        let inner = build_tracker(&config).map_err(|_| -2)?;
        self.inner = inner;
        self.config = config;
        if let Some(enabled) = predictions_enabled {
            self.predictions_enabled = enabled;
        }
        self.clear_session();
        Ok(())
    }

    fn reset(&mut self) {
        self.inner.reset();
        self.clear_session();
    }

    fn clear_session(&mut self) {
        self.miss_counts.clear();
        self.last_tracks.clear();
        self.last_timestamp_s = None;
        self.predictions.clear();
    }

    fn update(
        &mut self,
        timestamp_s: f64,
        detections: &[Detection],
        colors: Option<&[Option<[u8; 3]>]>,
    ) -> Result<i32, i32> {
        let tracks = match colors {
            Some(colors) => self
                .inner
                .update_with_appearance(timestamp_s, detections, colors),
            None => self.inner.update(timestamp_s, detections),
        }
        .map_err(map_error)?;
        self.record_misses(&tracks);
        self.last_tracks = tracks;
        self.last_timestamp_s = Some(timestamp_s);
        self.refresh_predictions()?;
        Ok(self.inner.associations().len() as i32)
    }

    fn record_misses(&mut self, tracks: &[TrackedObject]) {
        let mut next = Vec::new();
        let observed: Vec<u64> = self
            .inner
            .associations()
            .iter()
            .map(|link| link.track_id)
            .collect();
        for track in tracks {
            let misses = if observed.contains(&track.id) {
                0
            } else {
                self.miss_count(track.id).saturating_add(1)
            };
            next.push((track.id, misses));
        }
        if let Ok(lost) = self.inner.lost_tracks() {
            for track in lost {
                next.push((track.id, self.miss_count(track.id).saturating_add(1)));
            }
        }
        self.miss_counts = next;
    }

    fn miss_count(&self, id: u64) -> u32 {
        self.miss_counts
            .iter()
            .find(|(track_id, _)| *track_id == id)
            .map(|(_, count)| *count)
            .unwrap_or(0)
    }

    fn refresh_predictions(&mut self) -> Result<(), i32> {
        self.predictions.clear();
        if !self.predictions_enabled {
            return Ok(());
        }
        let Some(timestamp_s) = self.last_timestamp_s else {
            return Ok(());
        };
        for track in &self.last_tracks {
            if !track.observed {
                self.predictions.push(predicted_from(
                    track,
                    timestamp_s,
                    false,
                    self.miss_count(track.id),
                ));
            }
        }
        let lost = self.inner.lost_tracks().map_err(map_error)?;
        for track in lost {
            self.predictions.push(predicted_from(
                &track,
                timestamp_s,
                true,
                self.miss_count(track.id),
            ));
        }
        self.predictions.sort_by_key(|track| track.id);
        Ok(())
    }

    fn associations_for_row(&self, index: usize) -> Option<(u64, bool)> {
        let link = self
            .inner
            .associations()
            .iter()
            .find(|link| link.detection_index == index)?;
        let confirmed = self
            .last_tracks
            .iter()
            .find(|track| track.id == link.track_id)
            .map(|track| track.confirmed)
            .or_else(|| {
                self.inner.lost_tracks().ok().and_then(|lost| {
                    lost.iter()
                        .find(|track| track.id == link.track_id)
                        .map(|track| track.confirmed)
                })
            })
            .unwrap_or(false);
        Some((link.track_id, confirmed))
    }
}

fn predicted_from(
    track: &TrackedObject,
    timestamp_s: f64,
    lost: bool,
    frames_since_seen: u32,
) -> PredictedTrack {
    PredictedTrack {
        id: track.id,
        bbox: track.bbox,
        confirmed: track.confirmed,
        lost,
        age_s: timestamp_s - track.last_seen_s,
        frames_since_seen,
    }
}

fn map_error(error: TrackingError) -> i32 {
    match error {
        TrackingError::CapacityExceeded { .. } => -1,
        TrackingError::InvalidInput(_) | TrackingError::InvalidConfig(_) => -2,
        _ => -3,
    }
}

fn finite_positive_dim(value: f64) -> Option<u32> {
    if value.is_finite() && value >= 1.0 && value <= u32::MAX as f64 && value.fract() == 0.0 {
        Some(value as u32)
    } else {
        None
    }
}

fn optional_f64(value: f64) -> Result<Option<f64>, i32> {
    if value.is_nan() {
        Ok(None)
    } else if value.is_finite() {
        Ok(Some(value))
    } else {
        Err(-2)
    }
}

fn parse_config(row: &ConfigRow) -> Result<(BrowserConfig, Option<bool>), i32> {
    let profile = match row[0] {
        PROFILE_VIDEO => Profile::Video,
        PROFILE_SHARED_MOTION => Profile::SharedMotion,
        PROFILE_DENSE => Profile::Dense,
        PROFILE_UNSCORED => Profile::Unscored,
        PROFILE_LEGACY => Profile::Legacy,
        value if value.is_nan() => Profile::Video,
        _ => return Err(-2),
    };
    let width = if row[1].is_nan() {
        DEFAULT_WIDTH
    } else {
        finite_positive_dim(row[1]).ok_or(-2)?
    };
    let height = if row[2].is_nan() {
        DEFAULT_HEIGHT
    } else {
        finite_positive_dim(row[2]).ok_or(-2)?
    };
    let fps = if row[3].is_nan() { DEFAULT_FPS } else { row[3] };
    if !fps.is_finite() || fps <= 0.0 {
        return Err(-2);
    }
    let min_hits = match optional_f64(row[10])? {
        None => None,
        Some(value) if value >= 1.0 && value.fract() == 0.0 && value <= usize::MAX as f64 => {
            Some(value as usize)
        }
        Some(_) => return Err(-2),
    };
    let predictions = if row[13].is_nan() {
        None
    } else if row[13] == 0.0 {
        Some(false)
    } else if row[13] == 1.0 {
        Some(true)
    } else {
        return Err(-2);
    };
    Ok((
        BrowserConfig {
            profile,
            width,
            height,
            fps,
            max_age_s: optional_f64(row[4])?,
            max_lost_age_s: optional_f64(row[5])?,
            low_confidence_threshold: optional_f64(row[6])?,
            high_confidence_threshold: optional_f64(row[7])?,
            new_track_threshold: optional_f64(row[8])?,
            min_reactivation_iou: optional_f64(row[9])?,
            min_hits,
            high_min_iou: optional_f64(row[11])?,
            low_min_iou: optional_f64(row[12])?,
            max_mahalanobis_squared: optional_f64(row[14])?,
            measurement_variance: optional_f64(row[15])?,
        },
        predictions,
    ))
}

fn cap_capacity(mut config: TrackerConfig) -> TrackerConfig {
    config.max_tracks = config.max_tracks.min(CAPACITY);
    config.max_detections = config.max_detections.min(CAPACITY);
    config
}

fn apply_overrides(
    tracker: &MultiObjectTracker,
    browser: &BrowserConfig,
) -> Result<(TrackerConfig, Option<TwoStageConfig>, Option<OverlapConfig>), TrackingError> {
    let mut config = cap_capacity(tracker.config().clone());
    if let Some(value) = browser.max_age_s {
        config.max_age_s = value;
    }
    if let Some(value) = browser.min_hits {
        config.min_hits = value;
    }
    if let Some(value) = browser.max_mahalanobis_squared {
        config.max_mahalanobis_squared = value;
    }
    if let Some(value) = browser.measurement_variance {
        config.measurement_variance = value;
    }
    let mut two_stage = tracker.two_stage_config().copied();
    if let Some(stage) = two_stage.as_mut() {
        if let Some(value) = browser.max_lost_age_s {
            stage.max_lost_age_s = value;
        } else if browser.max_age_s.is_some() && stage.max_lost_age_s < config.max_age_s {
            stage.max_lost_age_s = config.max_age_s;
        }
        if let Some(value) = browser.low_confidence_threshold {
            stage.low_confidence_threshold = value;
        }
        if let Some(value) = browser.high_confidence_threshold {
            stage.high_confidence_threshold = value;
        }
        if let Some(value) = browser.new_track_threshold {
            stage.new_track_threshold = value;
        }
        if let Some(value) = browser.min_reactivation_iou {
            stage.min_reactivation_iou = value;
        }
    }
    let mut overlap = tracker.overlap_config().copied();
    if let Some(overlap) = overlap.as_mut() {
        if let Some(value) = browser.high_min_iou {
            overlap.high_min_iou = value;
        }
        if let Some(value) = browser.low_min_iou {
            overlap.low_min_iou = value;
        }
    }
    Ok((config, two_stage, overlap))
}

fn legacy_tracker() -> Result<MultiObjectTracker, TrackingError> {
    MultiObjectTracker::with_two_stage(
        TrackerConfig {
            max_tracks: CAPACITY,
            max_detections: CAPACITY,
            max_age_s: 0.5,
            min_hits: 2,
            max_mahalanobis_squared: 25.0,
            acceleration_spectral_density: 900.0,
            size_spectral_density: 100.0,
            measurement_variance: 100.0,
            initial_velocity_variance: 40000.0,
        },
        TwoStageConfig {
            low_confidence_threshold: 0.1,
            high_confidence_threshold: 0.35,
            new_track_threshold: 0.35,
            max_lost_age_s: 1.5,
            min_reactivation_iou: 0.15,
        },
    )
}

fn build_tracker(browser: &BrowserConfig) -> Result<MultiObjectTracker, TrackingError> {
    let mut tracker = match browser.profile {
        Profile::Video => {
            MultiObjectTracker::for_video(browser.width, browser.height, browser.fps)?
        }
        Profile::SharedMotion => {
            MultiObjectTracker::for_shared_motion_video(browser.width, browser.height, browser.fps)?
        }
        Profile::Dense => {
            MultiObjectTracker::for_dense_video(browser.width, browser.height, browser.fps)?
        }
        Profile::Unscored => {
            MultiObjectTracker::for_unscored_video(browser.width, browser.height, browser.fps)?
        }
        Profile::Legacy => legacy_tracker()?,
    };
    let needs_capacity_cap =
        tracker.config().max_tracks > CAPACITY || tracker.config().max_detections > CAPACITY;
    let needs_overrides = needs_capacity_cap
        || browser.max_age_s.is_some()
        || browser.max_lost_age_s.is_some()
        || browser.low_confidence_threshold.is_some()
        || browser.high_confidence_threshold.is_some()
        || browser.new_track_threshold.is_some()
        || browser.min_reactivation_iou.is_some()
        || browser.min_hits.is_some()
        || browser.high_min_iou.is_some()
        || browser.low_min_iou.is_some()
        || browser.max_mahalanobis_squared.is_some()
        || browser.measurement_variance.is_some();
    if needs_overrides {
        let (config, two_stage, overlap) = apply_overrides(&tracker, browser)?;
        tracker.reconfigure(config, two_stage, overlap)?;
    }
    Ok(tracker)
}

fn parse_detections(rows: &Rows, count: usize, use_color: bool) -> Result<ParsedDetections, i32> {
    let mut detections = Vec::with_capacity(count);
    let mut colors = Vec::new();
    for &[x_min, y_min, x_max, y_max, confidence, label, rgb, _] in &rows[..count] {
        if use_color {
            colors.push(if rgb == -1.0 {
                None
            } else if (0.0..=16777215.0).contains(&rgb) && rgb.fract() == 0.0 {
                let [_, r, g, b] = (rgb as u32).to_be_bytes();
                Some([r, g, b])
            } else {
                return Err(-2);
            });
        }
        let class_id = if label == -1.0 {
            None
        } else if (0.0..=u32::MAX as f64).contains(&label) && label.fract() == 0.0 {
            Some(label as u32)
        } else {
            return Err(-2);
        };
        detections.push(Detection {
            bbox: BoundingBox {
                x_min,
                y_min,
                x_max,
                y_max,
            },
            confidence,
            class_id,
        });
    }
    Ok((detections, colors))
}

thread_local! {
    static ROWS: RefCell<Rows> = const { RefCell::new([[0.0; STRIDE]; CAPACITY]) };
    static PREDICTIONS: RefCell<PredRows> = const { RefCell::new([[0.0; PRED_STRIDE]; CAPACITY]) };
    static CONFIG: RefCell<ConfigRow> = const { RefCell::new([f64::NAN; CONFIG_LEN]) };
    static TRACKER: RefCell<BrowserTracker> = RefCell::new(BrowserTracker::new());
}

fn write_predictions(tracker: &BrowserTracker) {
    PREDICTIONS.with_borrow_mut(|rows| {
        rows.fill([0.0; PRED_STRIDE]);
        for (row, track) in rows.iter_mut().zip(&tracker.predictions) {
            row[0] = track.id as f64;
            row[1] = track.bbox.x_min;
            row[2] = track.bbox.y_min;
            row[3] = track.bbox.x_max;
            row[4] = track.bbox.y_max;
            row[5] = u8::from(track.confirmed) as f64;
            row[6] = track.age_s;
            row[7] = track.frames_since_seen as f64;
        }
    });
}

/// Offset of the f64 detection buffer. Write [x1, y1, x2, y2, score, class_id, 0, 0]
/// for each input row. Class -1 means unknown. Re-create the JavaScript view
/// after each update because WebAssembly may have grown its linear memory.
#[no_mangle]
pub extern "C" fn buffer_ptr() -> *mut f64 {
    ROWS.with(|rows| rows.as_ptr().cast::<f64>())
}

/// Offset of the 16-slot f64 configuration buffer. Unused overrides stay NaN.
#[no_mangle]
pub extern "C" fn config_ptr() -> *mut f64 {
    CONFIG.with(|row| row.as_ptr().cast::<f64>())
}

/// Offset of the predicted-track buffer. Each row is
/// [id, x1, y1, x2, y2, confirmed, age_s, frames_since_seen].
#[no_mangle]
pub extern "C" fn predictions_ptr() -> *mut f64 {
    PREDICTIONS.with(|rows| rows.as_ptr().cast::<f64>())
}

/// Apply the configuration buffer and restart IDs. Return 0 on success,
/// -2 for invalid settings.
#[no_mangle]
pub extern "C" fn configure() -> i32 {
    CONFIG.with_borrow(|row| match parse_config(row) {
        Ok((config, predictions)) => {
            TRACKER.with_borrow_mut(|tracker| match tracker.configure(config, predictions) {
                Ok(()) => {
                    ROWS.with_borrow_mut(|rows| rows.fill([0.0; STRIDE]));
                    write_predictions(tracker);
                    0
                }
                Err(code) => code,
            })
        }
        Err(code) => code,
    })
}

/// Enable or disable predicted-box output without changing association.
/// Return 0 on success, -2 if `enabled` is not 0 or 1.
#[no_mangle]
pub extern "C" fn set_predictions(enabled: i32) -> i32 {
    if enabled != 0 && enabled != 1 {
        return -2;
    }
    TRACKER.with_borrow_mut(|tracker| {
        tracker.predictions_enabled = enabled == 1;
        if tracker.refresh_predictions().is_err() {
            return -3;
        }
        write_predictions(tracker);
        0
    })
}

/// Number of coasting predicted tracks from the last successful update.
/// Zero when predictions are disabled.
#[no_mangle]
pub extern "C" fn predictions_count() -> i32 {
    TRACKER.with_borrow(|tracker| tracker.predictions.len() as i32)
}

/// 1 if predicted-box output is enabled, otherwise 0.
#[no_mangle]
pub extern "C" fn predictions_enabled() -> i32 {
    TRACKER.with_borrow(|tracker| i32::from(tracker.predictions_enabled))
}

/// Clear state and restart IDs for a new video or after a seek.
/// Profile and prediction settings stay in effect.
#[no_mangle]
pub extern "C" fn reset() {
    TRACKER.with_borrow_mut(|tracker| tracker.reset());
    ROWS.with_borrow_mut(|rows| rows.fill([0.0; STRIDE]));
    PREDICTIONS.with_borrow_mut(|rows| rows.fill([0.0; PRED_STRIDE]));
}

/// Count consumed detections. On success, columns 6 and 7 are ID and
/// confirmation (0/1) in original row order. ID 0 indicates suppression.
/// Return -1 for capacity, -2 for invalid input, -3 for other core errors.
/// On failure no frame is committed and output columns must be ignored.
#[no_mangle]
pub extern "C" fn update(timestamp_s: f64, count: usize) -> i32 {
    update_frame(timestamp_s, count, false)
}

/// Same ABI as update, except input column 6 holds packed 0xRRGGBB or -1.
/// Rewrite this column before every call. Output still holds the assigned ID.
#[no_mangle]
pub extern "C" fn update_with_appearance(timestamp_s: f64, count: usize) -> i32 {
    update_frame(timestamp_s, count, true)
}

fn update_frame(timestamp_s: f64, count: usize, use_color: bool) -> i32 {
    if count > CAPACITY {
        return -1;
    }
    ROWS.with_borrow_mut(|rows| {
        let (detections, colors) = match parse_detections(rows, count, use_color) {
            Ok(parsed) => parsed,
            Err(code) => return code,
        };
        TRACKER.with_borrow_mut(|tracker| {
            let result = if use_color {
                tracker.update(timestamp_s, &detections, Some(&colors))
            } else {
                tracker.update(timestamp_s, &detections, None)
            };
            let assigned = match result {
                Ok(assigned) => assigned,
                Err(code) => return code,
            };
            for row in &mut rows[..count] {
                row[6..].fill(0.0);
            }
            for (index, row) in rows.iter_mut().enumerate().take(count) {
                if let Some((track_id, confirmed)) = tracker.associations_for_row(index) {
                    row[6] = track_id as f64;
                    row[7] = u8::from(confirmed) as f64;
                }
            }
            write_predictions(tracker);
            assigned
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use covryn::tracking::DetectionAssociation;

    type FrameIds = Vec<(usize, u64)>;

    fn carton(cx: f64, score: f64) -> Detection {
        Detection {
            bbox: BoundingBox {
                x_min: cx - 20.0,
                y_min: 120.0,
                x_max: cx + 20.0,
                y_max: 200.0,
            },
            confidence: score,
            class_id: Some(0),
        }
    }

    fn native_video() -> MultiObjectTracker {
        MultiObjectTracker::for_video(416, 416, 10.0).unwrap()
    }

    fn ids(tracker: &MultiObjectTracker) -> Vec<(usize, u64)> {
        tracker
            .associations()
            .iter()
            .map(|link| (link.detection_index, link.track_id))
            .collect()
    }

    fn browser_ids(tracker: &BrowserTracker) -> Vec<(usize, u64)> {
        tracker
            .inner
            .associations()
            .iter()
            .map(|link: &DetectionAssociation| (link.detection_index, link.track_id))
            .collect()
    }

    fn short_gap_frames() -> Vec<Vec<Detection>> {
        (0..36)
            .map(|n| {
                if (8..11).contains(&n) || (18..26).contains(&n) {
                    Vec::new()
                } else {
                    vec![carton(60.0 + 5.0 * n as f64, 0.9)]
                }
            })
            .collect()
    }

    fn crossing_frames() -> Vec<Vec<Detection>> {
        (0..20)
            .map(|n| {
                let x = if n < 10 {
                    180.0 + 2.0 * n as f64
                } else {
                    216.0 + 4.0 * (n - 10) as f64
                };
                // Keep object A then object B. Sorting would hide the ID swap.
                vec![carton(x, 0.9), carton(416.0 - x, 0.9)]
            })
            .collect()
    }

    fn run_pair(
        frames: &[Vec<Detection>],
        predictions: bool,
    ) -> (Vec<FrameIds>, Vec<Vec<PredictedTrack>>) {
        let mut native = native_video();
        let mut browser = BrowserTracker::new();
        browser.predictions_enabled = predictions;
        let mut native_ids = Vec::new();
        let mut predicted = Vec::new();
        for (n, detections) in frames.iter().enumerate() {
            let time = n as f64 / 10.0;
            native.update(time, detections).unwrap();
            browser.update(time, detections, None).unwrap();
            assert_eq!(browser_ids(&browser), ids(&native), "frame {n}");
            native_ids.push(ids(&native));
            predicted.push(browser.predictions.clone());
        }
        (native_ids, predicted)
    }

    #[test]
    fn default_profile_matches_native_for_video() {
        let frames = short_gap_frames();
        run_pair(&frames, false);
        run_pair(&crossing_frames(), false);
        let mixed = vec![
            vec![carton(40.0, 0.9), carton(200.0, 0.55)],
            vec![carton(45.0, 0.4), carton(205.0, 0.9)],
            vec![],
            vec![carton(55.0, 0.9)],
        ];
        run_pair(&mixed, true);
    }

    #[test]
    fn three_and_eight_frame_gaps_keep_id_with_continuous_predictions() {
        let (_, predicted) = run_pair(&short_gap_frames(), true);
        for frame in [8, 9, 10] {
            assert_eq!(predicted[frame].len(), 1, "gap frame {frame}");
            assert_eq!(predicted[frame][0].id, 1);
            assert_eq!(predicted[frame][0].frames_since_seen, (frame - 7) as u32);
            assert!(predicted[frame][0].confirmed);
        }
        assert_eq!(predicted[11], Vec::<PredictedTrack>::new());
        for (offset, tracks) in predicted[18..26].iter().enumerate() {
            let frame = 18 + offset;
            assert_eq!(tracks.len(), 1, "gap frame {frame}");
            assert_eq!(tracks[0].id, 1);
            assert_eq!(tracks[0].frames_since_seen, (frame - 17) as u32);
        }
        let (ids, _) = run_pair(&short_gap_frames(), true);
        assert_eq!(ids[11], vec![(0, 1)]);
        assert_eq!(ids[26], vec![(0, 1)]);
    }

    #[test]
    fn predictions_do_not_change_associations() {
        let frames = short_gap_frames();
        let (without, _) = run_pair(&frames, false);
        let (with, predicted) = run_pair(&frames, true);
        assert_eq!(without, with);
        assert!(predicted[0].is_empty());
        assert!(!predicted[9].is_empty());
    }

    #[test]
    fn crossing_objects_swap_ids_on_the_default_profile() {
        let (ids, _) = run_pair(&crossing_frames(), true);
        assert_eq!(ids[9], vec![(0, 1), (1, 2)]);
        assert_eq!(ids[10], vec![(0, 2), (1, 1)]);
    }

    #[test]
    fn configure_legacy_and_reject_invalid_settings() {
        let mut tracker = BrowserTracker::new();
        let legacy = BrowserConfig {
            profile: Profile::Legacy,
            ..BrowserConfig::default()
        };
        tracker.configure(legacy, Some(false)).unwrap();
        tracker.update(0.0, &[carton(40.0, 0.4)], None).unwrap();
        assert_eq!(browser_ids(&tracker), vec![(0, 1)]);

        let mut video = BrowserTracker::new();
        video.update(0.0, &[carton(40.0, 0.4)], None).unwrap();
        assert!(browser_ids(&video).is_empty());

        let mut row = [f64::NAN; CONFIG_LEN];
        row[0] = 9.0;
        assert_eq!(parse_config(&row).unwrap_err(), -2);
        row[0] = PROFILE_VIDEO;
        row[3] = 0.0;
        assert_eq!(parse_config(&row).unwrap_err(), -2);

        let override_cfg = BrowserConfig {
            new_track_threshold: Some(0.35),
            high_confidence_threshold: Some(0.35),
            ..BrowserConfig::default()
        };
        let mut custom = BrowserTracker::new();
        custom.configure(override_cfg, None).unwrap();
        custom.update(0.0, &[carton(40.0, 0.4)], None).unwrap();
        assert_eq!(browser_ids(&custom), vec![(0, 1)]);
    }

    #[test]
    fn dense_profile_is_capped_to_wasm_capacity() {
        let config = BrowserConfig {
            profile: Profile::Dense,
            ..BrowserConfig::default()
        };
        let tracker = build_tracker(&config).unwrap();
        assert_eq!(tracker.config().max_tracks, CAPACITY);
        assert_eq!(tracker.config().max_detections, CAPACITY);
        assert!(tracker.overlap_config().is_some());
    }
}

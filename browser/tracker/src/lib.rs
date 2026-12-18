//! Single-stream WebAssembly adapter for Covryn's Rust tracker.
//! Coordinates passed by the caller are in a 416-pixel reference space.
//! Each module instance owns one tracker and one bounded transfer buffer.

use covryn::tracking::{
    BoundingBox, Detection, MultiObjectTracker, TrackerConfig, TrackingError, TwoStageConfig,
};
use std::cell::RefCell;

const CAPACITY: usize = 256;
const STRIDE: usize = 8;
type Rows = [[f64; STRIDE]; CAPACITY];

thread_local! {
    static ROWS: RefCell<Rows> = const { RefCell::new([[0.0; STRIDE]; CAPACITY]) };
    static TRACKER: RefCell<MultiObjectTracker> = RefCell::new(new_tracker());
}

fn new_tracker() -> MultiObjectTracker {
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
    .expect("fixed browser tracker configuration must be valid")
}

/// Offset of the f64 buffer. Write [x1, y1, x2, y2, score, class_id, 0, 0]
/// for each input row. Class -1 means unknown. Re-create the JavaScript view
/// after each update because WebAssembly may have grown its linear memory.
#[no_mangle]
pub extern "C" fn buffer_ptr() -> *mut f64 {
    ROWS.with(|rows| rows.as_ptr().cast::<f64>())
}

/// Clear state and restart IDs for a new video or after a seek.
#[no_mangle]
pub extern "C" fn reset() {
    TRACKER.with_borrow_mut(|tracker| tracker.reset());
    ROWS.with_borrow_mut(|rows| rows.fill([0.0; STRIDE]));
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
                    return -2;
                });
            }
            let class_id = if label == -1.0 {
                None
            } else if (0.0..=u32::MAX as f64).contains(&label) && label.fract() == 0.0 {
                Some(label as u32)
            } else {
                return -2;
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
        TRACKER.with_borrow_mut(|tracker| {
            let result = if use_color {
                tracker.update_with_appearance(timestamp_s, &detections, &colors)
            } else {
                tracker.update(timestamp_s, &detections)
            };
            let tracks = match result {
                Ok(tracks) => tracks,
                Err(TrackingError::CapacityExceeded { .. }) => return -1,
                Err(TrackingError::InvalidInput(_)) => return -2,
                Err(_) => return -3,
            };
            for row in &mut rows[..count] {
                row[6..].fill(0.0);
            }
            for link in tracker.associations() {
                // The Rust core returns active tracks sorted by ID. Every
                // consumed detection has exactly one active observed track.
                let index = tracks
                    .binary_search_by_key(&link.track_id, |track| track.id)
                    .expect("association must have an observed track");
                let row = &mut rows[link.detection_index];
                row[6] = link.track_id as f64;
                row[7] = u8::from(tracks[index].confirmed) as f64;
            }
            tracker.associations().len() as i32
        })
    })
}

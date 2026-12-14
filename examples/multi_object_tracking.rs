//! Run: cargo run --locked --release --features tracking --example multi_object_tracking
use filterpy_rust_core::tracking::{BoundingBox, Detection, MultiObjectTracker, TrackerConfig};

fn detection(left: f64) -> Detection {
    Detection {
        bbox: BoundingBox {
            x_min: left,
            y_min: 10.0,
            x_max: left + 20.0,
            y_max: 40.0,
        },
        confidence: 0.9,
        class_id: Some(1),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut tracker = MultiObjectTracker::new(TrackerConfig {
        max_tracks: 8,
        max_detections: 8,
        max_age_s: 0.5,
        min_hits: 2,
        ..TrackerConfig::default()
    })?;

    // Supply boxes from any detector in one consistent coordinate system.
    // Timestamps are seconds and must increase, including empty frames.
    let frames = [
        (0.0, vec![detection(0.0), detection(100.0)]),
        (0.1, vec![detection(100.5), detection(0.5)]), // Detection order changes.
        (0.2, vec![]), // Short occlusion: retained tracks are predictions.
        (0.3, vec![detection(1.5), detection(101.5)]),
    ];

    println!("time_s,id,x_min,x_max,observed,confirmed");
    for (timestamp_s, detections) in frames {
        for track in tracker.update(timestamp_s, &detections)? {
            println!(
                "{timestamp_s:.1},{},{:.2},{:.2},{},{}",
                track.id, track.bbox.x_min, track.bbox.x_max, track.observed, track.confirmed,
            );
        }
    }
    Ok(())
}

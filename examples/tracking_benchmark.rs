//! Native association/filtering latency on deterministic, separated trajectories.
//!
//! cargo run --release --features tracking --example tracking_benchmark
//! cargo run --release --features tracking --example tracking_benchmark -- --tracks 16,64,128 --frames 500
//!
//! This is a service-time microbenchmark, not a detector, a crowded-scene
//! accuracy evaluation, or an end-to-end real-time guarantee. Input generation
//! and correctness checks are outside the timed update call. Linux RSS/HWM
//! describe the whole process, and HWM includes all earlier cases in this run.

use filterpy_rust_core::tracking::{
    BoundingBox, Detection, MultiObjectTracker, TrackedObject, TrackerConfig,
};
use std::env;
use std::fs;
use std::process;
use std::time::Instant;

const WARMUP_FRAMES: usize = 100;
const FRAME_INTERVAL_S: f64 = 1.0 / 30.0;
const SPACING: f64 = 80.0;
const ORIGIN: f64 = 100.0;
const VELOCITY_X: f64 = 0.3;
const VELOCITY_Y: f64 = -0.2;

struct Options {
    tracks: Vec<usize>,
    frames: usize,
}

struct CaseResult {
    tracks: usize,
    frames: usize,
    detection_count: usize,
    observed_output_count: usize,
    predicted_only_output_count: usize,
    update_latency_samples_us: Vec<f64>,
    p50_us: f64,
    p95_us: f64,
    p99_us: f64,
    max_us: f64,
    mean_us: f64,
    vm_rss_kib: Option<u64>,
    vm_hwm_kib: Option<u64>,
}

fn options() -> Result<Option<Options>, String> {
    let mut args = env::args().skip(1);
    let mut tracks = vec![16, 64, 128];
    let mut frames = 500;
    while let Some(argument) = args.next() {
        match argument.as_str() {
            "--tracks" => {
                let value = args
                    .next()
                    .ok_or("--tracks requires a comma-separated list")?;
                tracks = value
                    .split(',')
                    .map(|part| {
                        part.parse::<usize>()
                            .map_err(|_| "--tracks requires positive integers".to_owned())
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                if tracks.iter().any(|&count| !(1..=1024).contains(&count)) {
                    return Err("Each --tracks value must be between 1 and 1024".to_owned());
                }
            }
            "--frames" => {
                frames = args
                    .next()
                    .ok_or("--frames requires an integer")?
                    .parse::<usize>()
                    .map_err(|_| "--frames requires a positive integer".to_owned())?;
                if !(1..=1_000_000).contains(&frames) {
                    return Err("--frames must be between 1 and 1000000".to_owned());
                }
            }
            "--help" | "-h" => {
                println!(
                    "Usage: tracking_benchmark [--tracks 16,64,128] [--frames 500]\n\
                     Runs 100 untimed warmup updates per case, then measures update calls.\n\
                     Use a release build. Results are JSON; no files are written."
                );
                return Ok(None);
            }
            _ => return Err(format!("Unknown argument: {argument}")),
        }
    }
    Ok(Some(Options { tracks, frames }))
}

fn grid_columns(count: usize) -> usize {
    (count as f64).sqrt().ceil() as usize
}

fn observed(frame: usize, identity: usize) -> bool {
    // One missing observation per trajectory per 97 frames, with staggered gaps.
    frame == 0 || !(frame + identity * 7).is_multiple_of(97)
}

fn detections(count: usize, frame: usize) -> Vec<Detection> {
    let timestamp_s = frame as f64 * FRAME_INTERVAL_S;
    let columns = grid_columns(count);
    let mut result = Vec::with_capacity(count);
    for identity in 0..count {
        if !observed(frame, identity) {
            continue;
        }
        let center_x = ORIGIN + (identity % columns) as f64 * SPACING + VELOCITY_X * timestamp_s;
        let center_y = ORIGIN + (identity / columns) as f64 * SPACING + VELOCITY_Y * timestamp_s;
        result.push(Detection {
            bbox: BoundingBox {
                x_min: center_x - 6.0,
                y_min: center_y - 9.0,
                x_max: center_x + 6.0,
                y_max: center_y + 9.0,
            },
            confidence: 0.95,
            class_id: Some(0),
        });
    }
    // Input ordering cannot stand in for an identity association.
    if frame % 2 == 1 {
        result.reverse();
    }
    if !result.is_empty() {
        let shift = (frame * 13 + 3) % result.len();
        result.rotate_left(shift);
    }
    result
}

fn validate_outputs(
    outputs: &[TrackedObject],
    ids_by_trajectory: &mut [Option<u64>],
    frame: usize,
) -> Result<usize, String> {
    let count = ids_by_trajectory.len();
    if outputs.len() != count {
        return Err(format!(
            "Frame {frame}: expected {count} active tracks, got {}",
            outputs.len()
        ));
    }
    let columns = grid_columns(count);
    let timestamp_s = frame as f64 * FRAME_INTERVAL_S;
    let mut seen = vec![false; count];
    let mut observed_count = 0;
    for track in outputs {
        let center_x = (track.bbox.x_min + track.bbox.x_max) * 0.5;
        let center_y = (track.bbox.y_min + track.bbox.y_max) * 0.5;
        let column = ((center_x - ORIGIN - VELOCITY_X * timestamp_s) / SPACING).round();
        let row = ((center_y - ORIGIN - VELOCITY_Y * timestamp_s) / SPACING).round();
        if !column.is_finite()
            || !row.is_finite()
            || column < 0.0
            || row < 0.0
            || column >= columns as f64
            || row >= count as f64
        {
            return Err(format!(
                "Frame {frame}: track {} left the reference grid",
                track.id
            ));
        }
        let identity = row as usize * columns + column as usize;
        if identity >= count || seen[identity] {
            return Err(format!(
                "Frame {frame}: duplicate or unknown reference trajectory"
            ));
        }
        let expected_x = ORIGIN + column * SPACING + VELOCITY_X * timestamp_s;
        let expected_y = ORIGIN + row * SPACING + VELOCITY_Y * timestamp_s;
        // A generous check on this quiet fixture, not an accuracy claim.
        if (center_x - expected_x).abs() > 1.0 || (center_y - expected_y).abs() > 1.0 {
            return Err(format!(
                "Frame {frame}: track {} drifted from its quiet trajectory",
                track.id
            ));
        }
        match ids_by_trajectory[identity] {
            Some(expected_id) if track.id != expected_id => {
                return Err(format!(
                    "Frame {frame}: trajectory {identity} changed ID from {expected_id} to {}",
                    track.id
                ));
            }
            None => {
                if ids_by_trajectory.contains(&Some(track.id)) {
                    return Err(format!("Frame {frame}: duplicate track ID {}", track.id));
                }
                ids_by_trajectory[identity] = Some(track.id);
            }
            _ => {}
        }
        if track.observed != observed(frame, identity) {
            return Err(format!(
                "Frame {frame}: incorrect observation status for trajectory {identity}"
            ));
        }
        if frame >= 2 && !track.confirmed {
            return Err(format!(
                "Frame {frame}: trajectory {identity} was not confirmed"
            ));
        }
        seen[identity] = true;
        observed_count += usize::from(track.observed);
    }
    Ok(observed_count)
}

fn linux_process_memory() -> (Option<u64>, Option<u64>) {
    let Ok(status) = fs::read_to_string("/proc/self/status") else {
        return (None, None);
    };
    let field = |name| {
        status.lines().find_map(|line| {
            let mut parts = line.split_whitespace();
            if parts.next()? != name {
                return None;
            }
            let value = parts.next()?.parse::<u64>().ok()?;
            // Linux reports these fields as kB, meaning 1024-byte units.
            if parts.next()? == "kB" {
                Some(value)
            } else {
                None
            }
        })
    };
    (field("VmRSS:"), field("VmHWM:"))
}

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    // Nearest-rank quantile; at least one measured update is required by CLI.
    let index = ((fraction * sorted.len() as f64).ceil() as usize).saturating_sub(1);
    sorted[index]
}

fn run_case(count: usize, frames: usize) -> Result<CaseResult, String> {
    let config = TrackerConfig {
        max_tracks: count,
        max_detections: count,
        max_age_s: 0.5,
        min_hits: 2,
        ..TrackerConfig::default()
    };
    let mut tracker = MultiObjectTracker::new(config).map_err(|error| error.to_string())?;
    let mut ids = vec![None; count];
    let mut elapsed_us = Vec::with_capacity(frames);
    let mut detection_count = 0;
    let mut observed_output_count = 0;
    for frame in 0..WARMUP_FRAMES + frames {
        let input = detections(count, frame);
        let timestamp_s = frame as f64 * FRAME_INTERVAL_S;
        let outputs = if frame < WARMUP_FRAMES {
            tracker
                .update(timestamp_s, &input)
                .map_err(|error| error.to_string())?
        } else {
            let start = Instant::now();
            let result = tracker.update(timestamp_s, &input);
            let elapsed = start.elapsed().as_secs_f64() * 1_000_000.0;
            let outputs = result.map_err(|error| error.to_string())?;
            elapsed_us.push(elapsed);
            outputs
        };
        // Warmup validates active counts and IDs before any timed update.
        // Checks continue outside the timed region throughout the experiment.
        let observed_outputs = validate_outputs(&outputs, &mut ids, frame)?;
        if observed_outputs != input.len() {
            return Err(format!(
                "Frame {frame}: observed output count differs from detection count"
            ));
        }
        if frame >= WARMUP_FRAMES {
            detection_count += input.len();
            observed_output_count += observed_outputs;
        }
    }
    let mean_us = elapsed_us.iter().sum::<f64>() / elapsed_us.len() as f64;
    let update_latency_samples_us = elapsed_us.clone();
    elapsed_us.sort_by(f64::total_cmp);
    let (vm_rss_kib, vm_hwm_kib) = linux_process_memory();
    Ok(CaseResult {
        tracks: count,
        frames,
        detection_count,
        observed_output_count,
        predicted_only_output_count: count * frames - observed_output_count,
        update_latency_samples_us,
        p50_us: percentile(&elapsed_us, 0.50),
        p95_us: percentile(&elapsed_us, 0.95),
        p99_us: percentile(&elapsed_us, 0.99),
        max_us: *elapsed_us.last().unwrap(),
        mean_us,
        vm_rss_kib,
        vm_hwm_kib,
    })
}

fn optional_integer(value: Option<u64>) -> String {
    value.map_or_else(|| "null".to_owned(), |number| number.to_string())
}

fn report(results: &[CaseResult]) {
    let executable_bytes = env::current_exe()
        .ok()
        .and_then(|path| fs::metadata(path).ok())
        .map(|metadata| metadata.len());
    println!("{{");
    println!("  \"schema_version\": 1,");
    println!("  \"package_version\": \"{}\",", env!("CARGO_PKG_VERSION"));
    println!("  \"os\": \"{}\",", env::consts::OS);
    println!("  \"architecture\": \"{}\",", env::consts::ARCH);
    println!("  \"debug_assertions\": {},", cfg!(debug_assertions));
    println!(
        "  \"executable_bytes\": {},",
        optional_integer(executable_bytes)
    );
    println!("  \"warmup_frames_per_case\": {WARMUP_FRAMES},");
    println!("  \"frame_interval_s\": {FRAME_INTERVAL_S:.12},");
    println!("  \"workload\": \"Deterministic separated constant-velocity boxes; reordered inputs; one missing observation per trajectory per 97 frames; all detections have the same class\",");
    println!("  \"timing_scope\": \"Synchronous tracker.update call, including association, filtering, internal copies, and output construction; excludes input generation, validation, output destruction, and reporting\",");
    println!("  \"memory_scope\": \"Whole-process Linux VmRSS/VmHWM after each case; HWM includes earlier cases; null when unavailable\",");
    println!("  \"quantile_method\": \"nearest rank\",");
    println!("  \"tracker_configuration\": \"TrackerConfig::default() with max_tracks=max_detections=case size, max_age_s=0.5, min_hits=2\",");
    println!("  \"interpretation\": \"Service-time microbenchmark and quiet-fixture ID checks; not detector latency, crowded-scene accuracy, hard-real-time assurance, or a hardware-independent performance claim\",");
    println!("  \"cases\": [");
    for (index, result) in results.iter().enumerate() {
        println!("    {{");
        println!("      \"configured_tracks\": {},", result.tracks);
        println!("      \"active_tracks_final\": {},", result.tracks);
        println!("      \"measured_updates\": {},", result.frames);
        println!(
            "      \"detection_observations\": {},",
            result.detection_count
        );
        println!(
            "      \"observed_track_outputs\": {},",
            result.observed_output_count
        );
        println!(
            "      \"predicted_only_track_outputs\": {},",
            result.predicted_only_output_count
        );
        println!("      \"stable_ids_checked\": true,");
        println!(
            "      \"update_latency_samples_us\": {:?},",
            result.update_latency_samples_us
        );
        println!("      \"update_latency_us\": {{\"p50\": {:.6}, \"p95\": {:.6}, \"p99\": {:.6}, \"max\": {:.6}, \"mean\": {:.6}}},",
            result.p50_us, result.p95_us, result.p99_us, result.max_us, result.mean_us);
        println!(
            "      \"linux_process_memory_kib\": {{\"vm_rss\": {}, \"vm_hwm\": {}}}",
            optional_integer(result.vm_rss_kib),
            optional_integer(result.vm_hwm_kib)
        );
        println!(
            "    }}{}",
            if index + 1 == results.len() { "" } else { "," }
        );
    }
    println!("  ]");
    println!("}}");
}

fn run() -> Result<(), String> {
    let Some(options) = options()? else {
        return Ok(());
    };
    let mut results = Vec::with_capacity(options.tracks.len());
    for count in options.tracks {
        results.push(run_case(count, options.frames)?);
    }
    report(&results);
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("tracking_benchmark: {error}");
        process::exit(1);
    }
}

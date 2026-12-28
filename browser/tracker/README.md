# Browser WASM tracker

This crate compiles Covryn's Rust tracker to WebAssembly for the browser demo
and other JavaScript callers. Coordinates must stay in one pixel space for the
whole session. The playground scales the longer image side to 416 before each
update.

The default profile is native `MultiObjectTracker::for_video(416, 416, 10.0)`.
That is the v0.2.0 overlap matcher: class and NIS gates, then overlap
assignment. It is not the v0.1.0 NIS-only matcher that this module used before.

## Build and test

Rust 1.87 or newer is required.

```sh
rustup target add wasm32-unknown-unknown
cargo test --manifest-path browser/tracker/Cargo.toml --locked
cargo build --manifest-path browser/tracker/Cargo.toml --target wasm32-unknown-unknown --release --locked
node browser/tracker/test.mjs
```

`test.mjs` checks the raw ABI, profile selection, predicted boxes, a 3-frame
and 8-frame gap, a two-object crossing, and a parity fixture against native
`for_video`.

## JavaScript API

Existing callers can keep `buffer_ptr`, `reset`, `update` and
`update_with_appearance`. Those functions still write the assigned ID and
confirmation flag into columns 6 and 7 of each detection row. ID 0 means the
row was suppressed. Failed frames return `-1` (capacity), `-2` (invalid input)
or `-3` (other core errors) and do not commit.

The default matching **did** change. A module that only calls `update` now
uses the video profile above. Births need score `>= 0.60`. High-confidence
matches need `>= 0.50`. Scores in `[0.10, 0.50)` can support a confirmed
active track. Select `legacy` to restore the previous NIS-only settings
(`R = 100`, thresholds `0.35`, active `0.5 s`, retained `1.5 s`).

Optional wrapper: [`covryn.mjs`](covryn.mjs).

```js
import { loadTracker } from "./covryn.mjs";

const tracker = await loadTracker(wasmBytes, {
  profile: "video",
  width: 416,
  height: 416,
  fps: 10,
  predictions: true,
});
const { associations, predictions } = tracker.update(0.0, [
  { bbox: [40, 120, 80, 200], confidence: 0.9, class_id: 0 },
]);
```

### Configuration

Call `configure()` after writing the 16-slot buffer at `config_ptr()`. Unused
overrides stay `NaN`. `configure()` rebuilds the tracker and restarts IDs.

| Slot | Field | Default |
| ---: | --- | --- |
| 0 | profile: `0` video, `1` shared_motion, `2` dense, `3` unscored, `4` legacy | video |
| 1 | width | 416 |
| 2 | height | 416 |
| 3 | processed fps | 10 |
| 4 | `max_age_s` | profile |
| 5 | `max_lost_age_s` | profile |
| 6 | low confidence threshold | profile |
| 7 | high confidence threshold | profile |
| 8 | new-track threshold | profile |
| 9 | `min_reactivation_iou` | profile |
| 10 | `min_hits` | profile |
| 11 | high overlap floor | profile |
| 12 | low overlap floor | profile |
| 13 | predictions `0`/`1` | `0` (off) |
| 14 | NIS gate | profile |
| 15 | measurement variance | profile |

`video`, `shared_motion`, `dense` and `unscored` call the matching native
factories. Width, height and fps must match the coordinate space and the rate
of **processed** frames. Dense native tracking allows 512 tracks; this module
caps every profile at 256 tracks and 256 detections.

`set_predictions(0|1)` turns predicted-box output on or off without changing
IDs or associations. `reset()` clears tracks and keeps the current profile.

### Predicted boxes

Predicted output is opt-in. After a successful update, `predictions_count()`
and `predictions_ptr()` report coasting tracks: active tracks that missed this
frame, plus confirmed tracks retained after `max_age_s`. Each row is

```text
[id, x1, y1, x2, y2, confirmed, age_s, frames_since_seen]
```

`age_s` is time since the last matched detection. `frames_since_seen` counts
consecutive missed updates. Observed tracks stay in the detection rows only.
A predicted box is a motion estimate, not a detection. Counting and export
should keep using current-frame associations.

On the synthetic 10 fps carton path used by the tests, default `for_video`
kept ID 1 through gaps of 3 and 8 frames and emitted a predicted box on every
missed frame. Two objects that crossed between samples still swapped IDs.

## Limits

- 256 detections per frame and 256 tracks, including retained lost IDs.
- Default video lifetime: active for `1.5 / fps` seconds, retained until
  `max(1.5 s, active duration)` after the last sighting.
- Optional RGB appearance uses the existing `update_with_appearance` column.
- IDs belong to one session. A seek or model change needs `reset()`.
- The tracker does not run a detector, decode video or count crossings.
- Fast motion, long gaps and crossings can still change IDs. Validate on the
  target camera before using the output for counts.

## Timing

`node browser/tracker/bench.mjs` timed the release WASM module in Node.js
22.24.0 on a 4-vCPU Intel Xeon KVM guest. The default video profile ran 500
updates, seven times, after a warmup. Every twelfth-frame cycle included three
empty frames so prediction work was present when enabled. Each sample is one
`update()` call after the detection rows were already written. Instantiation,
configuration and drawing are excluded.

| Boxes | Predictions | Median p50 | Median p95 |
| ---: | --- | ---: | ---: |
| 1 | off | 0.009 ms | 0.010 ms |
| 8 | off | 0.059 ms | 0.063 ms |
| 32 | off | 0.253 ms | 0.265 ms |
| 1 | on | 0.009 ms | 0.009 ms |
| 8 | on | 0.058 ms | 0.070 ms |
| 32 | on | 0.252 ms | 0.277 ms |

The release module was 211,163 bytes. These are host WASM timings for this
synthetic input. They are not detector latency, browser playback rate or a
tracking-quality score. Repeat the command on the target machine before using
the numbers for capacity planning.

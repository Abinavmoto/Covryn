Covryn v0.2.0 adds optional video tracking settings to the Rust and Python APIs, replay and counting commands. Existing calls keep their previous defaults.

## Try a real recording

[Watch the 24-second truck comparison](https://github.com/Abinavmoto/Covryn/blob/v0.2.0/docs/Covryn-Field-Replay.mp4) or [replay one apple-grading event](https://github.com/Abinavmoto/Covryn/blob/v0.2.0/docs/RECORDING.md). ID 4 disappears for two frames. Its two observations beyond the counting band are 117 ms apart. A 500 ms window accepts the crossing. A 100 ms window rejects it.

In a fresh environment with standard CPython 3.10–3.14, run

```sh
python -m pip install --only-binary=:all: "numpy>=1.24"
python -m pip install --no-index --only-binary=:all: --find-links https://github.com/Abinavmoto/Covryn/releases/expanded_assets/v0.2.0 covryn==0.2.0
python -m covryn.count --demo
```

The demo prints two synthetic crossings. To try real detections from the repository root, run

```sh
covryn-count examples/connectors/apple.jsonl
covryn-count examples/connectors/apple.jsonl --max-event-gap-s 0.1
```

For a regular stream, try `MultiObjectTracker.for_video` or pass the processed frame rate with `--video-fps`. [Choose a profile](https://github.com/Abinavmoto/Covryn/blob/v0.2.0/docs/MULTI_OBJECT_TRACKING.md#video-profile) for scored detections, preselected boxes or recovery after a stop.

## What the industrial test showed

Across [9,000 previously unused construction frames](https://github.com/Abinavmoto/Covryn/tree/v0.2.0/benchmarks/mot/holdout), Covryn with shared motion matched 1,712 truck appearances versus OC-SORT’s 525. It also produced 7,089 false boxes versus 3,782, and 23 ID switches versus 19. All 30 tracker and clip combinations reproduced their early outputs without later frames.

The BoostTrack++ and Frigate adaptations missed the 67% recall, false-positive and identity targets. They remain benchmark code. Each clip has one labelled truck. These measurements cannot establish line-count accuracy or safety suitability.

## Downloads

The four stable-ABI wheels cover Linux x86-64 and ARM64 with glibc 2.28+, Windows x64 and macOS 11+ on Apple Silicon. SHA256SUMS covers the wheels and Python source distribution. Native Rust consumers can use the [tagged dependency](https://github.com/Abinavmoto/Covryn/tree/v0.2.0#rust) with Rust 1.87+.

[Installation](https://github.com/Abinavmoto/Covryn/blob/v0.2.0/docs/INSTALLATION.md) · [Changes since v0.1.0](https://github.com/Abinavmoto/Covryn/compare/v0.1.0...v0.2.0)

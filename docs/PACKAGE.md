# Covryn

Streaming state estimation and object tracking in Rust and Python.

Covryn takes timestamped measurements or detections from your own detector.
Use a linear Kalman filter to estimate a signal, smooth a recorded trajectory
with the Rauch–Tung–Striebel smoother, or associate 2D boxes across frames.
Tracking reports the detection rows behind each assigned ID. Image-plane
IDs can change during occlusions and do not establish physical identity.

## Python

```sh
python -m pip install --only-binary=:all: "numpy>=1.24"
python -m pip install --no-index --only-binary=:all: --find-links https://github.com/Abinavmoto/Covryn/releases/expanded_assets/v0.2.0 covryn==0.2.0
python -m covryn.count --demo
```

The synthetic demo emits one crossing in each direction. Replay a
[recorded detection stream](https://github.com/Abinavmoto/Covryn/blob/main/examples/connectors/COUNTING.md)
with `covryn-replay detections.jsonl` or count it with
`covryn-count detections.jsonl`. These commands require only the installed
package and NumPy. Existing `filterpy_rust` imports are supported.

## Rust

```sh
cargo add covryn --git https://github.com/Abinavmoto/Covryn.git --tag v0.2.0 --features tracking
```

The default crate includes filtering, smoothing and scalar sensor estimation.
The optional `tracking` feature adds no dependencies. The native library
uses the standard library and heap allocation. Minimum Rust version 1.87.

[Installation and source builds](https://github.com/Abinavmoto/Covryn/blob/main/docs/INSTALLATION.md) ·
[API](https://github.com/Abinavmoto/Covryn/blob/main/docs/API.md) ·
[Limits](https://github.com/Abinavmoto/Covryn/blob/main/docs/COMPATIBILITY.md) ·
[Interactive replay](https://abinavmoto.github.io/Covryn/replay.html) ·
[MIT license](https://github.com/Abinavmoto/Covryn/blob/main/LICENSE)

# Covryn browser demo

[Try Covryn on GitHub Pages](https://abinavmoto.github.io/Covryn/) · [Published files](https://github.com/Abinavmoto/Covryn/tree/gh-pages) · [CPU measurements](../benchmarks/detection/README.md)

Try the **Cups** scene. Select YOLOX-Nano and NanoDet on the same image and
count the visible cups yourself. Change the display threshold from 35% to 50%.
For a motion test open a short public MP4 or WebM supported by your browser.
A video adds track IDs. An asterisk means the second observation needed to
confirm the track has not yet arrived. A still image only tests detection.

![Browser detection output](demo.jpg)

[London by spacedust2019](https://www.flickr.com/photos/ruben9/1313155495),
[CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). The screenshot
shows the re-encoded photo with model predictions. Several overlapping boxes
can refer to one bus. A box count is not a count of unique objects.

## Local use and webcam

For camera access open [Covryn on GitHub Pages](https://abinavmoto.github.io/Covryn/)
directly, or run the site on localhost. Camera access requires browser
permission. To run a local copy without building, download [index.html](https://github.com/Abinavmoto/Covryn/raw/refs/heads/gh-pages/index.html)
and open it in a recent Chromium browser. Alternatively, serve the published branch.

```sh
git clone --depth 1 --branch gh-pages https://github.com/Abinavmoto/Covryn.git covryn-demo
python -m http.server 8080 --bind 127.0.0.1 --directory covryn-demo
```

Open [localhost](http://127.0.0.1:8080). Choose **Webcam**, allow camera
access, move a cup, and press **Stop** to release the camera. No account,
GPU server or API key is needed. The app requests the selected model and
ONNX Runtime Web assets over the network. It does not transmit input media
or detections. Model hosts and the runtime CDN are external dependencies.
Avoid sensitive footage and keep the Python CLI available for offline use.

## Output and constraints

- The detector uses ONNX Runtime Web 1.20.1 on a single WebAssembly thread.
  It verifies the model's SHA-256. Browser resampling, decoding and runtime
  versions can change boxes and scores relative to the Python CPU connector.
- Each browser stream uses the actual Rust tracker compiled to WebAssembly.
  Updates scale to 416 reference pixels. IDs are session-local. Changing
  models restarts the stream. The browser processes available frames with
  the video playback clock. It can skip frames. Use the [Python connector](../examples/connectors/)
  for sequential video analysis and a source manifest.
- **Export JSONL** saves up to 600 processed records, including hidden
  detections down to 0.10 and up to 256 boxes per frame. Original pixel
  coordinates use left, top, right, bottom. Video records include associations
  by detection index. A null ID means no track claimed the row. Use
  `python -m examples.connectors.replay covryn-yolo.jsonl` to replay the
  detections with the same tracking settings. Exports use processed frame
  numbers, not original video frame numbers. Save before switching sources.
- The benchmark table comes from the committed Python runs. The live timer
  covers browser preprocessing through suppression, then the tracker bridge.
  Screen rendering, file reading and model load are separate.

## Rebuild the static site

From the source branch, install the local package, Python connector dependencies,
Rust, and Node.js. With rustup and a POSIX shell, run the following.

```sh
python -m pip install . -r examples/connectors/requirements.txt
rustup target add wasm32-unknown-unknown
RUSTFLAGS="--remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo --remap-path-prefix=$PWD=/covryn" \
  cargo build --manifest-path browser/tracker/Cargo.toml --target wasm32-unknown-unknown --release --locked
node browser/tracker/test.mjs
python -m browser.build
python -m http.server 8080 --directory dist/site --bind 127.0.0.1
```

The build downloads four checksum-pinned photos from the Open Images
validation split plus the unmodified [YOLOX-Nano checkpoint](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0).
See [photo sources and credits](photos.json), [YOLOX license](YOLOX-LICENSE.txt)
and [tracker notices](tracker/NOTICES.txt). The site embeds WebP samples,
the tracker and notices. It fetches the alternate
[NanoDet checkpoint](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_nanodet)
from OpenCV Zoo. The original photos are licensed under CC BY 2.0.

Publish only the contents of `dist/site/` to the root of `gh-pages`, including
`.nojekyll` and the checkpoint license. GitHub Pages can use **Deploy from a
branch → gh-pages → / (root)**. Rebuild after any change to the tracker,
connectors, model hashes, benchmark reports or demo sources.

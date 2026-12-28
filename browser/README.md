# Covryn playground, replay and whitepaper

[Detector](https://abinavmoto.github.io/Covryn/#demo) · [Whitepaper](https://abinavmoto.github.io/Covryn/whitepaper.html) · [Interactive replay](https://abinavmoto.github.io/Covryn/replay.html) · [Published files](https://github.com/Abinavmoto/Covryn/tree/gh-pages) · [CPU measurements](../benchmarks/detection/README.md)

The [home page](https://abinavmoto.github.io/Covryn/) opens on a synthetic
conveyor test. Play the captioned film or scrub through the interactive replay
to see which ID returned after a gap. Neither view needs model weights or a
camera. Select **Detector** to load the in-browser inference tools.

Read the [whitepaper](https://abinavmoto.github.io/Covryn/whitepaper.html)
for the origin story, a 30-second film, three tracking tests and examples
of what you could build. Use **Print / PDF** for a printable copy.

In the playground, try the **Cups** scene. Select YOLOX-Nano and NanoDet on the same image and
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

For camera access open [Covryn on GitHub Pages](https://abinavmoto.github.io/Covryn/#demo)
directly, or run the site on localhost. Camera access requires browser
permission. To run a local copy without building, download [index.html](https://github.com/Abinavmoto/Covryn/raw/refs/heads/gh-pages/index.html)
and open it in a recent Chromium browser. For the whitepaper, replay,
video and captions together, serve the published branch.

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
  Updates scale to 416 reference pixels. The default tracker profile is native
  v0.2.0 `for_video` overlap matching at 10 processed frames per second.
  IDs are session-local. Changing models restarts the stream. The browser uses
  each presented frame’s media timestamp. On older browsers it samples the
  playback clock only when the displayed-frame count increases. Processing can
  skip frames. Use the [Python connector](../examples/connectors/) for
  sequential video analysis and a source manifest. The
  [tracker module notes](tracker/README.md) list profiles, predicted-box
  output and the 256-box limit.
- **Export JSONL** saves up to 600 processed records, including hidden
  detections down to 0.10 and up to 256 boxes per frame. Original pixel
  coordinates use left, top, right, bottom. Video records include associations
  by detection index. A null ID means no track claimed the row. Use
  `python -m covryn.replay covryn-yolo.jsonl` to replay the
  detections with the same tracking settings. Exports use processed frame
  numbers starting at zero. These may differ from the original video frame
  numbers. Save before switching sources.
- The [directional counter](../examples/connectors/COUNTING.md) can replay a
  video or webcam export after you [install Covryn](../docs/INSTALLATION.md). Run
  `python -m covryn.count covryn-yolo.jsonl --class-id 41 > events.jsonl`
  for cups. The default rule uses a vertical line halfway across the image.
  Each event records the two observations that bracket a possible crossing.
  The guide includes a public video comparison and its limitations.
- The benchmark table comes from the committed Python runs. The live timer
  covers browser preprocessing through suppression, then the tracker bridge.
  Screen rendering, file reading and model load are separate.

## Compare motion and color

Open [the crossing experiment](https://abinavmoto.github.io/Covryn/crossing.html).
This self-contained page renders the synthetic input pixels, measures visible
colors and runs both assignments through the compiled Rust tracker. Scrub to
frame 10 or switch between the five scenes. A and B identify the objects for
scoring. The tracker sees only unlabeled detection rows and optional samples.

In the playground, **Use color on video** enables the same sampling for camera
and video input. Changing it starts a new session and clears the current
export. Exported detections include `appearance_rgb`, which the Python connector
can replay. Saving a trace may reveal colors in the scene. The display
threshold has no effect on sampling. For comparison on exactly the same
frames, replay one trace twice, removing only that field for the control.
Two browser playbacks may process different frames.

## The missing box test

After building the site, open `dist/site/replay.html` in a browser. The file
runs offline. Keep it next to `index.html` so the **Replay** link works.
Inspect the three synthetic scenes at 10 samples per second. Covryn keeps
the original ID through gaps of 3 and 8 missed observations. Both Covryn
and a previous-frame greedy IoU baseline (threshold 0.50) change ID after
16 misses and exchange both IDs at the crossing in frame 10. These tests
only measure association on the specified inputs.

The viewer uses [recorded assignments](replay/traces.json). With Covryn
installed, run `python browser/replay/replay.py` to verify the expected
switches and regenerate the data, then rebuild the site. The final still
shows [Hot Chocolate by Richard King](https://www.flickr.com/photos/zombie/2224571280),
[CC BY 2.0](https://creativecommons.org/licenses/by/2.0/), re-encoded with
YOLOX-Nano predictions overlaid. Keep the creator, source and license credits
when sharing the replay or film.

## Rebuild the static site

From the source branch, install the local package, Python connector dependencies,
Rust, and Node.js. With rustup and a POSIX shell, run the following.

```sh
python -m pip install . -r examples/connectors/requirements.txt
rustup target add wasm32-unknown-unknown
RUSTFLAGS="--remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo --remap-path-prefix=$PWD=/covryn" \
  cargo build --manifest-path browser/tracker/Cargo.toml --target wasm32-unknown-unknown --release --locked
cargo test --manifest-path browser/tracker/Cargo.toml --locked
node browser/tracker/test.mjs
node browser/test-frames.mjs
python -m unittest browser.test_social
python -m browser.build
python -m http.server 8080 --directory dist/site --bind 127.0.0.1
```

The [playground builder](build.py) writes `index.html`, the interactive
`replay.html`, the YOLOX-Nano weights and the license to `dist/site/`.
It also invokes the [whitepaper builder](paper/build.py), which assembles the chapters in
[paper/index.html](paper/index.html) with the [interactive figure](paper/figure.html),
[reader controls](paper/reader.js) and [stylesheet](paper/style.css). It writes `dist/site/whitepaper.html`
and copies the bundled `Covryn-Tracking.mp4`, `poster.jpg` and `captions.vtt`
alongside it. Open [the local whitepaper](http://127.0.0.1:8080/whitepaper.html)
and test the video and English captions over HTTP. These builds use the
checked-in media, so rendering a new film is optional. For article-only edits,
run `python -m browser.paper.build` to refresh the whitepaper and media.
The builder checks the frame rate and ID-switch totals against the published
results. Review the article and captions if those measurements change.

## Regenerate the film and poster

Install FFmpeg with libx264 and AAC support. The renderer captures the
built replay in Chromium with Playwright and generates an instrumental score.
The replay samples represent 10 observations per second. The 30-second film
plays selected scenes at a slower pace and encodes 30 video frames per second.

```sh
python -m pip install numpy playwright
python -m playwright install chromium
python browser/replay/replay.py
python -m browser.build
python browser/replay/render.py --check --output benchmark-output/replay-check
python browser/replay/render.py --output dist/site/Covryn-Tracking.mp4
```

Set `CHROMIUM_PATH` to use an existing Chromium executable. The check command
saves the opening poster, sampled frames and two browser screenshots in the
specified directory. Inspect these and the new MP4 before replacing the
source assets. Review [captions.vtt](paper/captions.vtt) against the edited
film and update its cue times and text if the scenes change. The captions
are a separate WebVTT track linked from the whitepaper. To retain a new
render in future builds, run the following after review.

```sh
cp benchmark-output/replay-check/poster.jpg browser/paper/poster.jpg
cp dist/site/Covryn-Tracking.mp4 browser/paper/Covryn-Tracking.mp4
python -m browser.paper.build
```

## Social previews

The build writes Open Graph and X card tags into the four HTML pages. Each
page has its own canonical URL, title and description. The shared 1200 × 630
[card](identity/social-preview.png) shows only the synthetic short-gap case.
The README links a [looping extract](replay/conveyor.gif) to the full replay.
Both assets are checked in. To regenerate them after changing the traces, use
Node.js, FFmpeg and the canvas package from the repository root.

```sh
npm install --no-save --no-package-lock --prefix benchmark-output/share @napi-rs/canvas@0.1.100
NODE_PATH="$PWD/benchmark-output/share/node_modules" node browser/replay/share.cjs
```

Inspect the card and GIF after regeneration. GitHub uses its own repository
social preview setting. The same PNG can be uploaded there separately.

## Sources and publication

The pages embed local WOFF2 copies of [Lato](https://fonts.google.com/specimen/Lato)
by Łukasz Dziedzic in weights 500, 700 and 900. Retain the original
[SIL Open Font License 1.1](replay/fonts/Lato-OFL.txt) when redistributing
the font files. The pages do not request fonts from Google.

The build downloads four checksum-pinned photos from the Open Images
validation split plus the unmodified [YOLOX-Nano checkpoint](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0).
See [photo sources and credits](photos.json), [YOLOX license](YOLOX-LICENSE.txt)
and [tracker notices](tracker/NOTICES.txt). The site embeds WebP samples,
the tracker and notices. It fetches the alternate
[NanoDet checkpoint](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_nanodet)
from OpenCV Zoo. The original photos are licensed under CC BY 2.0.

Publish only the contents of `dist/site/` to the root of `gh-pages`, including
`.nojekyll`, the checkpoint license, whitepaper, `social-preview.png`, poster, video and captions. GitHub Pages can use **Deploy from a
branch → gh-pages → / (root)**. Rebuild after any change to the tracker,
connectors, model hashes, benchmark reports or demo sources.

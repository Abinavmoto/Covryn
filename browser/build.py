"""Assemble the static demo. Run python -m browser.build from the repository root."""
import argparse
from base64 import b64encode
from hashlib import sha256
import html
import json
from pathlib import Path
from shutil import copyfile
from urllib.request import urlopen

import cv2
import numpy as np

from browser.replay import build as replay
from browser.social import write_page
from browser.paper import build as whitepaper
from benchmarks.detection.appearance import SCENES, render
from benchmarks.detection.occlusion import crossing
from examples.connectors.nanodet import CLASSES, MODEL_URL, MODEL_SHA256
from examples.connectors.yolox import YOLOX_SHA, YOLOX_URL

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "site"
BENCH = HERE.parent / "benchmarks" / "detection"


def get(path, url, digest):
    if path.exists():
        body = path.read_bytes()
    else:
        with urlopen(url, timeout=45) as response:
            body = response.read()
    if sha256(body).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {url}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
    return body


def samples(directory):
    records = json.loads((HERE / "photos.json").read_text(encoding="utf-8"))
    output = []
    for i, name in [(2, "London"), (0, "Street"), (1, "Cups"), (3, "Taxis")]:
        record = records[i]
        path = directory / (record["ImageID"] + ".jpg")
        raw = get(path, record["url"], record["sha256"])
        frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        ok, webp = cv2.imencode(".webp", frame, [cv2.IMWRITE_WEBP_QUALITY, 82])
        if not ok:
            raise ValueError("WebP encoding unavailable")
        output.append(dict(record, name=name, src="data:image/webp;base64," + b64encode(webp).decode()))
    return output


def summaries():
    models = json.loads((BENCH / "results.json").read_text(encoding="utf-8"))["models"]
    metrics = []
    for key, row in sorted(models.items(), key=lambda item: item[1]["p50_ms"]):
        scores = row["score_0.35"]
        metrics.append([key, f"{row['ap']*100:.1f}", f"{row['ap50']*100:.1f}",
                        f"{scores['precision']:.1%}", f"{scores['recall']:.1%}",
                        f"{row['p50_ms']:.1f} ms", f"{row['p95_ms']:.1f} ms"])
    video = []
    for name, filename in [("YOLOX-Nano", "video_yolox.json"), ("NanoDet", "video.json")]:
        result = json.loads((BENCH / filename).read_text(encoding="utf-8"))
        latency = result["latency"]["track_ms"]["p50"]
        fps = result["combined_frames_per_second"]
        video.append(f"{name} with Covryn processed {fps:.2f} frames/s. Median tracking took {latency:.2f} ms.")
    return metrics, " ".join(video)


def stylesheet():
    css = (SOURCE / "style.css").read_text(encoding="utf-8")
    return css.replace("/* fonts */", replay.font_faces())


def build_crossing(dist, wasm, logo, favicon):
    # Embed only the test inputs. Both assignments run locally in WebAssembly.
    scenes = {scene: [render(scene, frame, [x for _, x in visible])[1]
                      for frame, visible in enumerate(crossing())] for scene in SCENES}
    template = (SOURCE / "crossing.html").read_text(encoding="utf-8")
    template = template.replace("/*CSS*/", stylesheet()).replace("__WASM__", wasm)
    template = template.replace("__COVRYN_LOCKUP__", logo).replace("__FAVICON__", favicon)
    template = template.replace("__SCENES__", json.dumps(scenes, separators=(",", ":")))
    notes = [HERE / "tracker/NOTICES.txt", replay.FONTS / "Lato-OFL.txt"]
    template = template.replace("__NOTICES__", html.escape("\n".join(p.read_text(encoding="utf-8") for p in notes)))
    for name in ["tracking", "crossing"]:
        template = template.replace("/*" + name.upper() + "*/", (SOURCE / (name+".js")).read_text(encoding="utf-8"))
    write_page(dist / "crossing.html", template)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", type=Path, default=Path("data/demo"))
    parser.add_argument("--model", type=Path, default=Path("data/yolox_nano.onnx"))
    args = parser.parse_args()
    dist = HERE.parent / "dist" / "site"
    dist.mkdir(parents=True, exist_ok=True)
    weights = get(args.model, YOLOX_URL, YOLOX_SHA)
    (dist / "yolox_nano.onnx").write_bytes(weights)
    copyfile(HERE / "YOLOX-LICENSE.txt", dist / "YOLOX-LICENSE.txt")
    (dist / ".nojekyll").write_bytes(b"")
    wasm = HERE / "tracker/target/wasm32-unknown-unknown/release/covryn_web.wasm"
    metrics, video = summaries()
    data = dict(wasm=b64encode(wasm.read_bytes()).decode(), samples=samples(args.photos),
                models=dict(yolo=dict(file="yolox_nano.onnx", sha256=YOLOX_SHA, name="YOLOX-Nano"),
                            nano=dict(url=MODEL_URL, sha256=MODEL_SHA256, name="NanoDet")),
                classes=CLASSES, metrics=metrics, video=video)
    notice = (
        "YOLOX-Nano, Megvii, Inc. and its affiliates. Unmodified Apache-2.0 checkpoint.\n"
        + YOLOX_URL + "\nOpenCV Zoo NanoDet, Apache-2.0.\n" + MODEL_URL
        + "\nONNX Runtime Web © Microsoft, MIT. https://github.com/microsoft/onnxruntime\n"
        + "Open Images validation samples re-encoded as WebP with an optional box overlay.\n"
        + (HERE / "tracker/NOTICES.txt").read_text(encoding="utf-8") + (HERE / "YOLOX-LICENSE.txt").read_text(encoding="utf-8")
    )
    for license_path in sorted(replay.FONTS.glob("*-OFL.txt")):
        notice += "\n" + license_path.read_text(encoding="utf-8")
    page = (SOURCE / "index.html").read_text(encoding="utf-8")
    page = page.replace("/*CSS*/", stylesheet())
    logo = (replay.IDENTITY / "covryn-lockup-light.svg").read_text(encoding="utf-8")
    page = page.replace("__COVRYN_LOCKUP__", logo)
    favicon = replay.uri(replay.IDENTITY / "favicon.svg", "image/svg+xml")
    page = page.replace("__FAVICON__", favicon)
    for name in ["detector", "tracking", "frames", "app"]:
        page = page.replace("/*" + name.upper() + "*/", (SOURCE / (name+".js")).read_text(encoding="utf-8"))
    build_crossing(dist, data["wasm"], logo, favicon)
    replay.build(dist / "replay.html")
    whitepaper.build(dist)
    page = page.replace("__LICENSES__", html.escape(notice))
    page = page.replace("__DATA__", json.dumps(data, separators=(",", ":")).replace("<", r"\u003c"))
    write_page(dist / "index.html", page)
    print(f"Wrote {len(page):,} characters to {dist / 'index.html'}")


if __name__ == "__main__":
    main()

"""Assemble the reader, measured figure and captioned film without external resources."""
import html
import json
from pathlib import Path
from shutil import copyfile

from browser.replay import build as replay
from browser.social import write_page

HERE = Path(__file__).resolve().parent
REPO = "https://github.com/Abinavmoto/Covryn"
TESTED = "03856a989ef1bde633914967b485aaf2afaa69a7"
COUNTER = "cc49f730baafb1cd02287cb4489bd3a145cbe269"


def read(name):
    return (HERE / name).read_text(encoding="utf-8")


def build(dist):
    paper = read("index.html")
    data = json.loads((replay.ROOT / "traces.json").read_text(encoding="utf-8"))
    # Refuse to refresh the chart beside stale narrative results.
    expected = {"short_gaps": (2, 0), "expired": (1, 1), "crossing": (2, 2)}
    actual = {
        scene: tuple(frames[-1]["switches"][key] for key in ("iou", "covryn"))
        for scene, frames in data["scenes"].items()
    }
    if data["fps"] != 10 or actual != expected:
        raise ValueError("Update whitepaper findings and captions for the new traces")
    logo = (replay.IDENTITY / "covryn-lockup-light.svg").read_text(encoding="utf-8")
    for marker, body in [
        ("__FIGURE__", read("figure.html")),
        ("__TRACE__", json.dumps(data, separators=(",", ":")).replace("<", r"\u003c")),
        ("__LOGO__", logo), ("__LIGHT__", logo),
        ("__FAVICON__", replay.uri(replay.IDENTITY / "favicon.svg", "image/svg+xml")),
        ("__CONVEYOR__", read("conveyor.svg")),
        ("__REF__", f"{REPO}/blob/{TESTED}"),
        ("__REV__", f"{REPO}/tree/{TESTED}"),
        ("__COUNT__", f"{REPO}/blob/{COUNTER}/examples/connectors/COUNTING.md"),
        ("/*FONTS*/", replay.font_faces()),
        ("/*PAPER_CSS*/", read("style.css")),
        ("/*PAPER_JS*/", read("reader.js")),
        ("__NOTICES__", html.escape((replay.FONTS / "Lato-OFL.txt").read_text(encoding="utf-8"))),
    ]:
        if marker not in paper:
            raise ValueError(f"Missing template marker {marker}")
        paper = paper.replace(marker, body)
    dist.mkdir(parents=True, exist_ok=True)
    for filename in ("poster.jpg", "Covryn-Tracking.mp4", "captions.vtt"):
        copyfile(HERE / filename, dist / filename)
    write_page(dist / "whitepaper.html", paper)


if __name__ == "__main__":
    build(HERE.parents[1] / "dist" / "site")

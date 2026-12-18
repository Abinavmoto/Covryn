"""Static metadata for link unfurlers that do not execute JavaScript."""

from html import escape
from pathlib import Path
from shutil import copyfile
import struct


BASE = "https://abinavmoto.github.io/Covryn/"
IMAGE = Path(__file__).parent / "identity" / "social-preview.png"
ALT = "Synthetic conveyor replay. Covryn keeps ID 1 across gaps of 3 and 8 missed detections at 10 fps."
PAGES = {
    "index.html": (
        "Is it still the same carton? · Covryn",
        "A conveyor guard hides a carton. Watch when Covryn keeps its ID and when it loses it in this 30-second simulation. Then try your own video.",
    ),
    "replay.html": (
        "Does the carton keep its ID? · Covryn replay",
        "Step through the same synthetic detections with Covryn and a previous-frame IoU tracker. See where each loses the carton.",
    ),
    "crossing.html": (
        "When two boxes cross · Covryn",
        "Step through frame 10 with and without colour. See when colour preserves a track ID and when it causes a swap.",
    ),
    "whitepaper.html": (
        "What is Covryn? From sensor readings to object tracking",
        "Why I built Covryn, a Rust and Python library for estimating sensor values and following objects across frames. Explore three tracking tests.",
    ),
}


def write_page(destination, page):
    if page.count("__PAGE_META__") != 1:
        raise ValueError(f"Expected one metadata slot in {destination.name}")
    title, description = map(escape, PAGES[destination.name])
    url = BASE + ("" if destination.name == "index.html" else destination.name)
    kind = "article" if destination.name == "whitepaper.html" else "website"
    # Keep standalone whitepaper builds publishable too.
    with IMAGE.open("rb") as source:
        header = source.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n" or struct.unpack(">II", header[16:24]) != (1200, 630):
        raise ValueError("Expected a 1200 by 630 PNG for social previews")
    copyfile(IMAGE, destination.parent / IMAGE.name)
    image = BASE + IMAGE.name
    metadata = f"""<title>{title}</title>
<meta name="description" content="{description}">
<link rel="canonical" href="{url}">
<meta property="og:site_name" content="Covryn">
<meta property="og:type" content="{kind}">
<meta property="og:url" content="{url}">
<meta property="og:title" content="{title}">
<meta property="og:description" content="{description}">
<meta property="og:image" content="{image}">
<meta property="og:image:type" content="image/png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="{escape(ALT)}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{title}">
<meta name="twitter:description" content="{description}">
<meta name="twitter:image" content="{image}">
<meta name="twitter:image:alt" content="{escape(ALT)}">"""
    destination.write_text(page.replace("__PAGE_META__", metadata), encoding="utf-8")

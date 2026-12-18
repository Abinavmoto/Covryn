"""Render the frozen comparisons as a standalone SVG using only Python."""

import json
from pathlib import Path

HERE = Path(__file__).parent
NAVY = "#112846"
BLUE = "#2259c9"
CLAY = "#ac431e"
MUTED = "#445c77"


def chart(scores):
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="762" viewBox="0 0 1120 762" '
        'role="img" aria-labelledby="title desc">',
        '<title id="title">False positives and recall at different reporting settings</title>',
        '<desc id="desc">Each point is one setting on the same four videos. '
        'The bottom right represents higher recall and fewer false positives. '
        'The table below gives the exact scores.</desc>',
        '<rect width="1120" height="762" fill="#f8fbff"/>',
        '<g font-family="Arial, Liberation Sans, sans-serif">',
    ]

    def text(x, y, value, size=19, color=MUTED, bold=False, align="start"):
        lines.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                     f'font-weight="{700 if bold else 400}" text-anchor="{align}">{value}</text>')

    def line(x1, y1, x2, y2, color="#d7e2ef"):
        lines.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{color}" stroke-width="1.5"/>')

    def x(rate):
        return round(110 + (rate - 50) * 38)

    def y(count):
        return round(615 - count * .099)

    text(54, 47, "COVRYN   /   FOUR NEW DANCETRACK VIDEOS   /   4,811 FRAMES", 18, BLUE, True)
    text(52, 104, "What happens when a tracker reports more boxes?", 39, NAVY, True)
    text(54, 147, "False positives", 20, NAVY, True)
    for k in range(0, 4500, 1000):
        line(x(50), y(k), x(75), y(k))
        text(94, y(k) + 7, f"{k:,}", align="end")
    for rate in range(50, 76, 5):
        line(x(rate), y(0), x(rate), y(4400))
        text(x(rate), 647, f"{rate}%", align="middle")

    def point(key, title, dx, dy):
        row = scores[key]["COMBINED_SEQ"]
        cx, cy = x(100 * row["TP"] / (row["TP"] + row["FN"])), y(row["FP"])
        if key.startswith("ocsort"):
            color = CLAY
            lines.append(f'<path d="M{cx} {cy-10} l10 10 -10 10 -10 -10Z" fill="{color}"/>')
        else:
            color = BLUE
            lines.append(f'<circle cx="{cx}" cy="{cy}" r="8" stroke="white" stroke-width="1.5" fill="{color}"/>')
        text(cx + dx, cy + dy, title, 19, color, True, "end" if dx < 0 else "start")

    point("ocsort", "OC-SORT standard", 12, -22)
    point("streak", "Covryn, three strong reports", 15, 29)
    point("ocsort_one", "OC-SORT, one update", -10, -19)
    point("strong", "Covryn, strong only", 16, 9)
    point("ocsort_30", "OC-SORT, cutoff 0.30", -16, 7)
    point("ocsort_20", "OC-SORT, cutoff 0.20", -18, 6)
    point("ocsort_byte", "OC-SORT with BYTE", -18, 6)
    point("merged", "Covryn source", 17, 7)
    text(583, 691, "Recall (share of labelled appearances found)", 21, NAVY, True, "middle")
    text(54, 735, "The history experiment is almost identical to the source here. Only the source point is shown.", 18)
    lines.append("</g></svg>")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    results = json.loads((HERE / "results/holdout.json").read_bytes())
    (HERE / "tradeoffs.svg").write_bytes(chart(results["scores"]).encode("ascii"))

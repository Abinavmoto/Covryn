"""Synthetic identity controls. Run python -m benchmarks.detection.continuity.

Each run starts a fresh 416 x 416 tracker at 10 fps. Assignments include
tentative IDs. A crossing and a reversal share the same boxes, as do a stop
and a replacement behind a guard. Read switches alongside coverage and IDs
shared between targets. RGB samples are simulated.
"""

import json
from random import Random

from covryn import MultiObjectTracker
from .occlusion import FPS, SIZE, crossing


def scenes():
    """Yield target centres in pixels, with None for a hidden or absent part."""
    pairs = [tuple(x for _, x in frame) for frame in crossing()]
    yield "ambiguous_crossing", pairs
    yield "ambiguous_reversal", [tuple(sorted(pair)) for pair in pairs]

    # Reuse the same small detector errors in both input orders.
    rng = Random(37)
    jitter = [(rng.uniform(-2, 2), rng.uniform(-2, 2)) for _ in range(24)]
    for name, path in (
        ("steady", lambda t: (208 + 6 * t, 208 - 6 * t)),
        ("accelerating", lambda t: (208 + 6 * t + 0.2 * t**2, 208 - 5 * t)),
        ("turn_back", lambda t: (202 - 0.5 * t**2, 214 + 0.5 * t**2)),
        ("parallel", lambda t: (196 + 7 * t, 220 + 7 * t)),
        ("overtaking", lambda t: (208 + 10 * t, 208 + 4 * t)),
    ):
        frames = []
        for i, (dx, dx_other) in enumerate(jitter):
            a, b = path(i - 11.5)
            frames.append((a + dx, b + dx_other))
        yield name, frames
        if name == "steady":
            for gap, hidden in (("one_hidden", 1), ("both_hidden", 2)):
                yield gap, [(None,) * hidden + pair[hidden:] if 9 <= i < 15 else pair
                            for i, pair in enumerate(frames)]

    # While an obstruction hides one moving part, it stops or reverses.
    # On return it has advanced just 6 px since its last sighting.
    for name, speed in (("hidden_stop", 0), ("hidden_turn", -6)):
        frames = []
        for i, (dx, _) in enumerate(jitter):
            x = 100 + 6 * i if i < 9 else 154 + speed * (i - 15)
            frames.append((None if 9 <= i < 15 else x + dx,))
        yield name, frames
        if name == "hidden_stop":
            # Same observations, but a different part exits the obstruction.
            yield "hidden_replacement", [(x, None) if i < 9 else (None, x)
                                         for i, (x,) in enumerate(frames)]


COLOR_MODES = ("moderate", "illumination", "identical", "missing", "swapped",
               "distinct", "distinct_swapped")


def colors(mode, frame):
    """Simulated median RGB observations for two materials, before reordering."""
    samples = ((165, 75, 50), (40, 80, 80))
    if mode not in COLOR_MODES:
        raise ValueError(f"Unknown color control {mode}")
    if mode in ("distinct", "distinct_swapped"):
        samples = ((44, 102, 221), (250, 252, 255))
    if mode == "illumination" and frame >= 8:
        return tuple(tuple(c + 24 for c in rgb) for rgb in samples)
    if mode == "identical":
        return samples[0], samples[0]
    if mode == "missing" and 9 <= frame <= 12:
        return None, None
    if mode in ("swapped", "distinct_swapped") and frame >= 10:
        return samples[::-1]
    return samples


def evaluate(tracker, frames, reverse=False, color=None):
    """Count switches across assigned rows and immediate returns after true gaps."""
    visible = assigned = confirmed = switches = retained = gaps = recovered = 0
    first, last, seen, owners = {}, {}, {}, {}
    for i, pair in enumerate(frames):
        rows = [(x, label) for label, x in enumerate(pair) if x is not None]
        rows.sort(key=lambda row: row[0], reverse=reverse)
        boxes = [[x - 20, 120, x + 20, 200] for x, _ in rows]
        rgb = None
        if color is not None:
            samples = colors(color, i)
            rgb = [samples[label] for _, label in rows]
        tracks = tracker.update(i / FPS, boxes, scores=[0.9] * len(rows), appearance_rgb=rgb)
        links = tracker.associations()
        ids = {a.detection_index: a.track_id for a in links}
        if (len(ids) != len(links) or len(set(ids.values())) != len(links)
                or any(j not in range(len(rows)) for j in ids)):
            raise RuntimeError("Assignments must be one-to-one")
        visible += len(rows)
        assigned += len(ids)
        confirmed += sum(t.observed and t.confirmed for t in tracks)
        for j, (_, label) in enumerate(rows):
            identity = ids.get(j)
            if label in seen and seen[label][0] < i - 1:
                gaps += 1
                recovered += identity is not None and identity == seen[label][1]
            seen[label] = i, identity
            if identity is not None:
                switches += label in last and identity != last[label]
                retained += identity == first.setdefault(label, identity)
                owners.setdefault(identity, set()).add(label)
                last[label] = identity
    return dict(visible=visible, assigned=assigned, confirmed=confirmed,
                id_switches=switches, original_id=retained, gaps=gaps, recovered=recovered,
                shared_ids=sum(len(targets) > 1 for targets in owners.values()))


def video(*, recovery=False):
    return MultiObjectTracker.for_video(
        width=SIZE, height=SIZE, fps=FPS, observation_recovery=recovery,
    )


def both_orders(factory, frames, color=None):
    return {order: evaluate(factory(), frames, reverse, color)
            for order, reverse in (("ascending", False), ("descending", True))}


def report(factory=video):
    return {name: both_orders(factory, frames) for name, frames in scenes()}


def appearance_report(factory=video):
    return {name: {color: both_orders(factory, frames, color) for color in COLOR_MODES}
            for name, frames in scenes() if name.startswith("ambiguous_")}


if __name__ == "__main__":
    print(json.dumps(dict(motion=report(), recovery=report(lambda: video(recovery=True)),
                          appearance=appearance_report()), indent=2))

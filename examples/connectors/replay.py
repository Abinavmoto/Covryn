"""Compatibility entry point for the installed covryn.replay CLI."""

from covryn.replay import (
    SCHEMA, SIZE, STAGES, TRACKER, Session, main, make_tracker, parse_frame, track,
)

__all__ = [
    "SCHEMA", "SIZE", "STAGES", "TRACKER", "Session", "main", "make_tracker", "parse_frame", "track",
]


if __name__ == "__main__":
    main()

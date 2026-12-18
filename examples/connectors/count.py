"""Compatibility entry point for the installed covryn.count CLI."""

from covryn.count import DirectionalCounter, demo, main, read_records
from covryn.replay import SCHEMA, Session

__all__ = ["DirectionalCounter", "demo", "main", "read_records", "SCHEMA", "Session"]


if __name__ == "__main__":
    main()

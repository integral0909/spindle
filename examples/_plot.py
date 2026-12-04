"""Tiny text helpers shared by the examples."""

from __future__ import annotations

BARS = "_.:-=+*#%@"


def sparkline(values: list[float], width: int = 60) -> str:
    """Render a loss curve as one line of characters (high = dense)."""
    if not values:
        return ""
    step = max(1, len(values) // width)
    pts = [
        sum(values[i : i + step]) / len(values[i : i + step]) for i in range(0, len(values), step)
    ]
    lo, hi = min(pts), max(pts)
    span = hi - lo or 1.0
    return "".join(BARS[int((v - lo) / span * (len(BARS) - 1))] for v in pts)

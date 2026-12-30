"""Fill a whole track: a list of frame numbers with the ball's position where it was seen."""

import numpy as np

from .clock import CYCLE, repeat_phase, true_time
from .fill import fill_gap

LONGEST_GAP = 12   # pictures (about half a second)
CONTEXT = 8        # pictures used on each side of a gap
CUT = 150.0        # px per frame: faster than any ball, so the video was cut here


def rallies(frames, xy, longest_gap=LONGEST_GAP + 3, cut=CUT):
    """Split the visible frames where the ball is gone for long or jumps across the picture."""
    frames = np.asarray(frames)
    xy = np.asarray(xy, float)
    if len(frames) == 0:
        return []
    apart = np.diff(frames)
    speed = np.hypot(*np.diff(xy, axis=0).T) / apart
    return np.split(np.arange(len(frames)), np.where((apart > longest_gap) | (speed > cut))[0] + 1)


def fill_track(frames, xy, longest_gap=LONGEST_GAP):
    """Return one dict per frame that was missing and could be filled.

    `frames` and `xy` hold only the frames where the ball was seen.
    """
    frames = np.asarray(frames)
    xy = np.asarray(xy, float)
    rows = []
    for part in rallies(frames, xy):
        f, p = frames[part], xy[part]
        phase = repeat_phase(f, p)
        real = np.ones(len(f), bool) if phase is None else f % CYCLE != phase
        f, p, t = f[real], p[real], true_time(f[real], phase)
        for i in np.where(np.diff(t) > 1)[0]:
            length = t[i + 1] - t[i] - 1
            before, after = slice(max(0, i + 1 - CONTEXT), i + 1), slice(i + 1, i + 1 + CONTEXT)
            if length > longest_gap or len(t[before]) < 3 or len(t[after]) < 3:
                continue
            hidden = np.arange(f[i] + 1, f[i + 1])
            at_time = true_time(hidden, phase)
            gap = fill_gap(t[before], p[before], t[after], p[after], at_time)
            for number, (x, y), error in zip(hidden, gap.xy, gap.error, strict=True):
                rows.append(
                    {"frame": int(number), "x": float(x), "y": float(y), "kind": gap.kind, "error": float(error)}
                )
    return rows

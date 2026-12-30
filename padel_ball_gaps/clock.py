"""Find repeated pictures in a video and give every real picture its true time.

A 25 fps broadcast stored as 30 fps shows every sixth picture twice. The ball
seems to stop for one frame and then moves on, so speeds taken from frame
numbers are wrong. This module finds the repeats from the ball positions alone.
"""

import numpy as np

CYCLE = 6  # 25 fps in a 30 fps file: one repeat in every six frames


def repeat_phase(frames, xy, still=1.5, moving=4.0):
    """Return k if frames with `number % 6 == k` are repeats, or None.

    `frames` are the frame numbers where the ball is visible, `xy` its centre in
    pixels. Only frames between two clearly moving steps count, so a ball that
    is held or rolls slowly does not look like a repeat.
    """
    frames = np.asarray(frames)
    xy = np.asarray(xy, float)
    if len(frames) < 4:
        return None
    step = np.hypot(*np.diff(xy, axis=0).T)
    next_to = np.diff(frames) == 1
    repeats = np.zeros(CYCLE)
    checked = np.zeros(CYCLE)
    for i in range(1, len(step) - 1):
        if next_to[i - 1 : i + 2].all() and step[i - 1] > moving and step[i + 1] > moving:
            phase = frames[i + 1] % CYCLE
            checked[phase] += 1
            repeats[phase] += step[i] < still
    best = int(repeats.argmax())
    others = repeats.sum() - repeats[best]
    clear = repeats[best] >= 4 and repeats[best] >= 0.6 * checked[best] and others <= 0.25 * repeats[best]
    return best if clear else None


def true_time(frames, phase):
    """Frame numbers -> picture numbers: repeats get the time of the picture they repeat."""
    frames = np.asarray(frames)
    if phase is None:
        return frames.copy()
    return frames - (frames - phase + CYCLE) // CYCLE

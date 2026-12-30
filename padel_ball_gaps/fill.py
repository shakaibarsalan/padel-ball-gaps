"""Fill the frames where the ball could not be seen.

In the air the ball follows one simple curve: a straight line plus gravity.
So a gap holds either one flight, or two flights that meet where the ball
touched the floor, the glass, the net or a racket.
"""

from dataclasses import dataclass

import numpy as np

BALL = 10.0            # px, median width of the ball in the picture
GRAVITY = 1.5          # px per picture^2, median of the smooth flights at 25 pictures per second
GRAVITY_SPREAD = 0.45  # 1.2 at the far glass, 2.1 close to the camera
SIDEWAYS_SPREAD = 0.25


@dataclass
class Fill:
    xy: np.ndarray       # one row per hidden picture
    kind: str            # "flight" or "contact"
    contact: float | None  # when the ball touched something, in pictures after the last seen one
    miss: float          # how far apart the two flights pass each other, in px
    error: np.ndarray    # px, four out of five fills are at least this close


def expected_error(kind, length, miss=0.0):
    """How close four out of five fills are, in px.

    Read off the women's final and checked on the men's final. Two flights that
    pass each other far apart mean that the ball touched two things in the gap,
    and one touching point can't explain that.
    """
    if kind == "flight":
        return 1.4 + 0.06 * length + 0.044 * length**2
    return 2.7 + 1.0 * length + 0.42 * miss


def fit_flight(t, xy, noise=1.0):
    """Least squares for position, speed and acceleration, with gravity as a prior."""
    t = np.asarray(t, float)
    a = np.c_[np.ones(len(t)), t, t * t / 2] / noise
    px = np.linalg.lstsq(np.r_[a, [[0, 0, 1 / SIDEWAYS_SPREAD]]], np.r_[xy[:, 0] / noise, 0.0], rcond=None)[0]
    py = np.linalg.lstsq(
        np.r_[a, [[0, 0, 1 / GRAVITY_SPREAD]]], np.r_[xy[:, 1] / noise, GRAVITY / GRAVITY_SPREAD], rcond=None
    )[0]
    return np.c_[px, py]


def at(flight, t):
    t = np.atleast_1d(np.asarray(t, float))
    return np.c_[np.ones(len(t)), t, t * t / 2] @ flight


def _errors(flight, t, xy):
    return np.hypot(*(xy - at(flight, t)).T)


def last_flight(t, xy, longest=8, tolerance=2.5):
    """The flight the ball was on next to the gap. `t[0]` is the picture nearest to it."""
    n = min(3, len(t))
    if n == 3 and _errors(fit_flight(t[:3], xy[:3]), t[:3], xy[:3]).max() > tolerance:
        n = 2  # it touched something right before the gap
    best = fit_flight(t[:n], xy[:n])
    for m in range(n + 1, min(longest, len(t)) + 1):
        if n == 2:
            break
        flight = fit_flight(t[:m], xy[:m])
        if _errors(flight, t[:m], xy[:m]).max() > tolerance:
            break
        best = flight
    return best


def _through(flight, t0, p0, t1, p1, t):
    """The same curve, moved so that it starts in p0 and ends in p1."""
    off0, off1 = p0 - at(flight, t0)[0], p1 - at(flight, t1)[0]
    share = ((t - t0) / max(t1 - t0, 1e-9))[:, None]
    return at(flight, t) + (1 - share) * off0 + share * off1


def fill_gap(before_t, before, after_t, after, hidden_t, same_flight=4.0, around=4):
    """Positions for `hidden_t`, from the pictures seen before and after the gap."""
    before_t, after_t, t = (np.asarray(v, float) for v in (before_t, after_t, hidden_t))
    start, end = before_t[-1], after_t[0]
    bt, at_ = before_t - start, after_t - start
    t, n = t - start, end - start

    near_t = np.r_[bt[-around:], at_[:around]]
    near = np.r_[before[-around:], after[:around]]
    one = fit_flight(near_t, near)
    if _errors(one, near_t, near).max() <= same_flight:
        error = np.full(len(t), expected_error("flight", n - 1))
        return Fill(_through(one, 0.0, before[-1], n, after[0], t), "flight", None, 0.0, error)

    left = last_flight(bt[::-1], before[::-1])
    right = last_flight(at_, after)
    clock = np.linspace(0, n, int(round(n * 20)) + 1)
    apart = np.hypot(*(at(left, clock) - at(right, clock)).T)
    i = int(apart.argmin())
    touch = float(clock[i])
    point = (at(left, touch)[0] + at(right, touch)[0]) / 2
    first = _through(left, 0.0, before[-1], max(touch, 1e-6), point, t)
    second = _through(right, min(touch, n - 1e-6), point, n, after[0], t)
    miss = float(apart[i])
    error = np.full(len(t), expected_error("contact", n - 1, miss))
    return Fill(np.where((t <= touch)[:, None], first, second), "contact", touch, miss, error)

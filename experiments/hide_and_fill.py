"""Hide pieces of real ball tracks, fill them, and measure how far off the fills are.

    python experiments/hide_and_fill.py            both matches
    python experiments/hide_and_fill.py --json docs/results.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from padel_ball_gaps.clock import CYCLE, repeat_phase, true_time  # noqa: E402
from padel_ball_gaps.fill import BALL, GRAVITY, at, fill_gap, last_flight  # noqa: E402
from padel_ball_gaps.track import CONTEXT, rallies  # noqa: E402

LENGTHS = (1, 2, 3, 5, 8, 12)
STRIDE = 4


def tracks(xy):
    """Rallies as (frame number, true time, position), without the repeated pictures."""
    seen = np.where(~np.isnan(xy[:, 0]))[0]
    for part in rallies(seen, xy[seen]):
        frames = seen[part]
        if len(frames) < 30:
            continue
        phase = repeat_phase(frames, xy[frames])
        if phase is None:
            continue
        real = frames[frames % CYCLE != phase]
        yield real, true_time(real, phase), xy[real]


def cases(xy, length):
    """Every place where the ball is visible long enough to hide `length` pictures of it."""
    n = 2 * CONTEXT + length
    for frames, t, p in tracks(xy):
        for i in range(0, len(t) - n + 1, STRIDE):
            if t[i + n - 1] - t[i] == n - 1:
                yield frames[i : i + n], t[i : i + n] - t[i + CONTEXT - 1], p[i : i + n]


def line_by_frame_number(frames, t, p, hidden, left, right):
    """What most trackers do: connect the last and the next seen position, frame by frame."""
    share = (frames[hidden] - frames[left]) / (frames[right] - frames[left])
    return p[left] + share[:, None] * (p[right] - p[left])


def line(frames, t, p, hidden, left, right):
    share = (t[hidden] - t[left]) / (t[right] - t[left])
    return p[left] + share[:, None] * (p[right] - p[left])


def smooth_curve(frames, t, p, hidden, left, right):
    """A cubic with the speed measured on both sides of the gap."""
    n = t[right] - t[left]
    s = ((t[hidden] - t[left]) / n)[:, None]
    v0, v1 = (p[left] - p[left - 1]) * n, (p[right + 1] - p[right]) * n
    return (
        (2 * s**3 - 3 * s**2 + 1) * p[left] + (s**3 - 2 * s**2 + s) * v0
        + (3 * s**2 - 2 * s**3) * p[right] + (s**3 - s**2) * v1
    )


def flights(frames, t, p, hidden, left, right):
    return fill_gap(t[: left + 1], p[: left + 1], t[right:], p[right:], t[hidden]).xy


def live_line(frames, t, p, hidden, left, right):
    return p[left] + t[hidden][:, None] * (p[left] - p[left - 1])


def live_flight(frames, t, p, hidden, left, right):
    return at(last_flight(t[: left + 1][::-1], p[: left + 1][::-1]), t[hidden])


AFTER = {"line by frame number": line_by_frame_number, "straight line": line, "smooth curve": smooth_curve,
         "flights": flights}
LIVE = {"same speed": live_line, "flight": live_flight}


def touched(p):
    """True if the ball changed course inside or right next to the hidden pictures."""
    bend = p[2:] - 2 * p[1:-1] + p[:-2] - [0, GRAVITY]
    return bool((np.hypot(*bend.T) > 9).any())


def measure(xy, methods, length):
    errors = {name: [] for name in methods}
    contact = []
    left, right = CONTEXT - 1, CONTEXT + length
    hidden = np.arange(CONTEXT, right)
    for frames, t, p in cases(xy, length):
        contact.append(touched(p[left - 1 : right + 2]))
        for name, method in methods.items():
            guess = method(frames, t, p, hidden, left, right)
            errors[name].append(np.hypot(*(guess - p[hidden]).T))
    return {name: np.array(e) for name, e in errors.items()}, np.array(contact)


def summary(e):
    return {"median": round(float(np.median(e)), 1), "mean": round(float(e.mean()), 1),
            "within_ball": round(float((e <= BALL).mean() * 100), 1)}


def stated_error(xy):
    """How often the real position lies inside the error that `fill_gap` states."""
    rows = []
    for length in LENGTHS:
        hidden = np.arange(CONTEXT, CONTEXT + length)
        for _, t, p in cases(xy, length):
            gap = fill_gap(t[:CONTEXT], p[:CONTEXT], t[CONTEXT + length :], p[CONTEXT + length :], t[hidden])
            rows.append(np.c_[gap.error, np.hypot(*(gap.xy - p[hidden]).T)])
    return np.concatenate(rows)


def main():
    options = argparse.ArgumentParser()
    options.add_argument("--json", type=Path)
    options = options.parse_args()
    data = np.load(ROOT / "data" / "ball.npz")
    result = {}
    for match in data.files:
        xy = data[match]
        result[match] = {"after": {}, "live": {}}
        for kind, methods in (("after", AFTER), ("live", LIVE)):
            print(f"\n{match}, {'filled afterwards' if kind == 'after' else 'live, only the past is known'}")
            for length in LENGTHS:
                errors, contact = measure(xy, methods, length)
                rows = {name: {"all": summary(e), "in the air": summary(e[~contact]), "touched": summary(e[contact])}
                        for name, e in errors.items()}
                result[match][kind][length] = {"cases": len(contact), "touched": round(float(contact.mean()), 2)} | rows
                print(f"  {length:2d} hidden, {len(contact)} cases, touched something in {contact.mean():.0%}")
                for name, r in rows.items():
                    share = {part: f"{values['within_ball']:5.1f}%" for part, values in r.items()}
                    print(f"     {name:21s} mean {r['all']['mean']:5.1f} px  within a ball {share['all']}"
                          f"  (in the air {share['in the air']}, touched {share['touched']})")
        stated = stated_error(xy)
        inside = stated[:, 1] <= stated[:, 0]
        result[match]["stated"] = {"positions": len(stated), "inside": round(float(inside.mean() * 100), 1)}
        print(f"  {len(stated)} filled positions, {inside.mean():.1%} inside the stated error")
        for limit in (5, 10, 20):
            keep = stated[:, 0] <= limit
            good = (stated[keep, 1] <= BALL).mean()
            result[match]["stated"][f"limit {limit}"] = {"kept": round(float(keep.mean() * 100), 1),
                                                         "within_ball": round(float(good * 100), 1)}
            print(f"     stated error up to {limit:2d} px: {keep.mean():.0%} of the fills, {good:.0%} within a ball")
    if options.json:
        options.json.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()

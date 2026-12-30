import csv

import numpy as np
import pytest

from padel_ball_gaps import expected_error, fill_gap, fill_track, repeat_phase, true_time
from padel_ball_gaps.__main__ import main

G = 1.5


def flight(t, x0, y0, vx, vy):
    t = np.asarray(t, float)
    return np.c_[x0 + vx * t, y0 + vy * t + G * t * t / 2]


def bounce(t, when, x, y, vx, down, up):
    """A ball that reaches (x, y) at `when`, falling with `down` and leaving with `up`."""
    t = np.asarray(t, float) - when
    before = np.c_[x + vx * t, y + down * t + G * t * t / 2]
    after = np.c_[x + vx * t, y + up * t + G * t * t / 2]
    return np.where((t < 0)[:, None], before, after)


def as_video(xy, phase):
    """Show every sixth frame twice, like a 25 fps picture in a 30 fps file."""
    frames, rows, picture = [], [], 0
    while picture < len(xy):
        number = len(frames)
        if number % 6 == phase and number:
            rows.append(rows[-1])
        else:
            rows.append(xy[picture])
            picture += 1
        frames.append(number)
    return np.array(frames), np.array(rows)


@pytest.mark.parametrize("phase", range(1, 6))
def test_repeated_frames_are_found(phase):
    frames, xy = as_video(flight(np.arange(60), 100, 200, 12, -30), phase)
    assert repeat_phase(frames, xy) == phase


def test_a_normal_video_has_no_repeats():
    t = np.arange(60)
    assert repeat_phase(t, flight(t, 100, 200, 12, -30)) is None


def test_a_ball_in_the_hand_is_not_a_repeat():
    t = np.arange(60)
    assert repeat_phase(t, np.full((60, 2), 300.0)) is None


def test_repeats_get_the_time_of_the_picture_they_repeat():
    assert true_time(np.arange(12), 3).tolist() == [0, 1, 2, 2, 3, 4, 5, 6, 7, 7, 8, 9]
    assert true_time(np.arange(4), None).tolist() == [0, 1, 2, 3]


def split(xy, t, start, stop):
    before, hidden, after = t < start, (t >= start) & (t < stop), t >= stop
    return fill_gap(t[before], xy[before], t[after], xy[after], t[hidden]), xy[hidden]


def test_one_flight_is_followed_exactly():
    t = np.arange(24)
    gap, real = split(flight(t, 400, 500, 14, -20), t, 8, 16)
    assert gap.kind == "flight" and gap.contact is None
    assert np.abs(gap.xy - real).max() < 0.5


@pytest.mark.parametrize("when", [9.3, 11.0, 13.8])
def test_the_bounce_is_found_inside_the_gap(when):
    t = np.arange(24)
    gap, real = split(bounce(t, when, 700, 800, 9, 25, -17), t, 8, 16)
    assert gap.kind == "contact"
    assert gap.contact + 7 == pytest.approx(when, abs=0.3)
    assert np.abs(gap.xy - real).max() < 4


def test_a_straight_line_would_miss_the_bounce():
    t = np.arange(24)
    xy = bounce(t, 11.5, 700, 800, 9, 25, -17)
    line = xy[7] + (np.arange(1, 9) / 9)[:, None] * (xy[16] - xy[7])
    assert np.hypot(*(line - xy[8:16]).T).max() > 50


def test_the_fill_starts_and_ends_at_the_seen_ball():
    t = np.arange(24)
    xy = bounce(t, 11.5, 700, 800, 9, 25, -17)
    gap = fill_gap(t[:8], xy[:8], t[16:], xy[16:], np.array([7, 16]))
    assert np.allclose(gap.xy, xy[[7, 16]])


def test_the_stated_error_grows_with_the_gap_and_with_the_miss():
    assert expected_error("flight", 2) < expected_error("flight", 8) < expected_error("contact", 8)
    assert expected_error("contact", 5, 2) < expected_error("contact", 5, 40)


def test_a_track_is_filled_on_the_true_clock():
    real = bounce(np.arange(80), 41.4, 700, 800, 5, 25, -28)
    frames, xy = as_video(real, 2)
    seen = np.ones(len(frames), bool)
    seen[44:52] = False
    rows = fill_track(frames[seen], xy[seen])
    assert [r["frame"] for r in rows] == list(range(44, 52))
    assert np.abs(np.array([(r["x"], r["y"]) for r in rows]) - xy[44:52]).max() < 4


def test_long_gaps_and_cuts_stay_empty():
    t = np.arange(80)
    xy = flight(t, 100, 900, 6, -40)
    seen = (t < 30) | (t >= 50)
    assert fill_track(t[seen], xy[seen]) == []
    cut = np.where((t < 40)[:, None], xy, xy + [900, 0])
    seen = (t < 38) | (t >= 42)
    assert fill_track(t[seen], cut[seen]) == []


def test_empty_track():
    assert fill_track([], np.empty((0, 2))) == []


def test_command(tmp_path, capsys):
    xy = flight(np.arange(30), 400, 500, 14, -20)
    source, out = tmp_path / "ball.csv", tmp_path / "filled.csv"
    lines = [f"{i},{x},{y}" if not 12 <= i < 16 else f"{i},," for i, (x, y) in enumerate(xy)]
    source.write_text("frame,x,y\n" + "\n".join(lines) + "\n")
    main([str(source), str(out)])
    assert "26 frames seen, 4 filled" in capsys.readouterr().out
    rows = list(csv.DictReader(out.open()))
    assert [r["from"] for r in rows[11:17]] == ["seen", "flight", "flight", "flight", "flight", "seen"]
    assert float(rows[13]["x"]) == pytest.approx(xy[13, 0], abs=0.5)
    main([str(source), str(out), "--max-error", "0.1"])
    assert len(list(csv.DictReader(out.open()))) == 26

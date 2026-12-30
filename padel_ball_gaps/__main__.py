"""python -m padel_ball_gaps ball.csv filled.csv

The input has a row per frame: frame, x, y. Leave x and y empty where the ball wasn't seen.
"""

import argparse
import csv
import sys

import numpy as np

from .track import LONGEST_GAP, fill_track


def read(path):
    frames, xy = [], []
    with open(path, newline="") as file:
        for row in csv.DictReader(file):
            if row["x"].strip() and row["y"].strip():
                frames.append(int(row["frame"]))
                xy.append((float(row["x"]), float(row["y"])))
    order = np.argsort(frames)
    return np.array(frames, int)[order], np.array(xy, float).reshape(-1, 2)[order]


def write(path, frames, xy, filled):
    rows = [(int(f), round(x, 1), round(y, 1), "seen", "") for f, (x, y) in zip(frames, xy, strict=True)]
    rows += [(r["frame"], round(r["x"], 1), round(r["y"], 1), r["kind"], round(r["error"], 1)) for r in filled]
    with open(path, "w", newline="") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow(["frame", "x", "y", "from", "error"])
        out.writerows(sorted(rows))


def main(argv=None):
    options = argparse.ArgumentParser(prog="padel_ball_gaps", description="Fill the frames where the ball wasn't seen.")
    options.add_argument("track", help="CSV with frame, x, y; x and y empty where the ball wasn't seen")
    options.add_argument("out", help="CSV to write")
    options.add_argument("--longest", type=int, default=LONGEST_GAP, help="longest gap to fill, in pictures")
    options.add_argument("--max-error", type=float, help="leave out fills with a larger stated error, in px")
    options = options.parse_args(argv)
    frames, xy = read(options.track)
    filled = fill_track(frames, xy, options.longest)
    if options.max_error is not None:
        filled = [row for row in filled if row["error"] <= options.max_error]
    write(options.out, frames, xy, filled)
    print(f"{len(frames)} frames seen, {len(filled)} filled")


if __name__ == "__main__":
    sys.exit(main())

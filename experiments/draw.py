"""Draw the chart and the animation of the README. Needs Pillow and the data of get_data.py."""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

from hide_and_fill import tracks  # noqa: E402

from padel_ball_gaps import fill_gap  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, SOFT, GRID, PAPER = "#191919", "#666666", "#e6e6e6", "#ffffff"

# pixel -> court in metres, from the dataset (one fixed camera behind the court)
COURT = np.array([
    [0.026098095342145942, 0.014904213484550795, -19.946805713490495],
    [0.0004925894191014476, 0.12221633966441776, -39.13767794560289],
    [2.573098798160646e-05, 0.002983857630570546, 1.0],
])
LINES = [((0, 0), (10, 0)), ((10, 0), (10, 20)), ((10, 20), (0, 20)), ((0, 20), (0, 0)),
         ((0, 3.05), (10, 3.05)), ((0, 16.95), (10, 16.95)), ((5, 3.05), (5, 16.95))]
NET = ((0, 10), (10, 10))


def chart(results, path):
    """Share of filled positions within one ball width, men's final."""
    rows = results["men"]["after"]
    lengths = [int(n) for n in rows]
    width, height, left, right, top, bottom = 760, 400, 56, 190, 74, 52
    x = {n: left + (width - left - right) * (n - 1) / 11 for n in lengths}

    def y(v):
        return top + (height - top - bottom) * (1 - v / 100)

    def tick(at_x, at_y, anchor, text):
        return f'<text x="{at_x:.1f}" y="{at_y:.1f}" font-size="12" text-anchor="{anchor}" fill="{SOFT}">{text}</text>'

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        'font-family="system-ui, sans-serif">',
        "<title>Filled positions within one ball width of the real ball, by length of the gap</title>",
        f'<rect width="{width}" height="{height}" fill="{PAPER}"/>',
        f'<text x="{left - 36}" y="28" font-size="17" font-weight="600" fill="{INK}">'
        "How often the filled ball is within one ball width of the real one</text>",
        f'<text x="{left - 36}" y="49" font-size="13" fill="{SOFT}">'
        "Men's final, never used to choose a setting. 25 pictures are one second.</text>",
    ]
    for v in (0, 25, 50, 75, 100):
        out.append(f'<line x1="{left}" x2="{width - right}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{GRID}"/>')
        out.append(tick(left - 8, y(v) + 4, "end", f"{v}%"))
    for n in lengths:
        out.append(tick(x[n], height - bottom + 20, "middle", n))
    out.append(f'<text x="{(left + width - right) / 2}" y="{height - 10}" font-size="13" text-anchor="middle" '
               f'fill="{SOFT}">pictures in a row without the ball</text>')
    for name, label, color in (
        ("line by frame number", "straight line", ORANGE),
        ("smooth curve", "smooth curve", AQUA),
        ("flights", "two flights", BLUE),
    ):
        values = [rows[str(n)][name]["all"]["within_ball"] for n in lengths]
        points = " ".join(f"{x[n]:.1f},{y(v):.1f}" for n, v in zip(lengths, values, strict=True))
        out.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2" '
                   'stroke-linejoin="round" stroke-linecap="round"/>')
        for n, v in zip(lengths, values, strict=True):
            out.append(f'<circle cx="{x[n]:.1f}" cy="{y(v):.1f}" r="4" fill="{color}" stroke="{PAPER}" '
                       'stroke-width="2">'
                       f"<title>{label}, {n} hidden: {v:.0f}%</title></circle>")
        out.append(f'<text x="{x[lengths[-1]] + 12:.1f}" y="{y(values[-1]) + 4:.1f}" font-size="13" fill="{INK}">'
                   f"{label} {values[-1]:.0f}%</text>")
    out.append("</svg>")
    path.write_text("\n".join(out) + "\n")


def rally(xy, first_frame, pictures, seen=14, hidden=6):
    """A stretch of a real rally. After every 14 pictures with the ball, 6 are taken away."""
    for frames, t, p in tracks(xy):
        if first_frame in frames:
            i = int(np.where(frames == first_frame)[0][0])
            t, p = t[i : i + pictures] - t[i], p[i : i + pictures]
            break
    assert np.all(np.diff(t) == 1)
    gone = t % (seen + hidden) >= seen
    gone[t >= t[-1] - seen // 2] = False
    flights, line = np.full_like(p, np.nan), np.full_like(p, np.nan)
    starts = np.where(gone & ~np.r_[False, gone[:-1]])[0]
    for s in starts:
        e = s + int(np.argmin(gone[s:]))
        flights[s:e] = fill_gap(t[max(0, s - 8) : s], p[max(0, s - 8) : s], t[e : e + 8], p[e : e + 8], t[s:e]).xy
        share = (t[s:e] - t[s - 1]) / (t[e] - t[s - 1])
        line[s:e] = p[s - 1] + share[:, None] * (p[e] - p[s - 1])
    return t, p, gone, flights, line


def animation(xy, path, first_frame, pictures, scale=0.45):
    t, p, gone, flights, line = rally(xy, first_frame, pictures)
    size = (int(1920 * scale), int(1000 * scale))
    font, small = ImageFont.load_default(17), ImageFont.load_default(14)
    back = np.linalg.inv(COURT)

    def pixel(point):
        q = back @ [*point, 1]
        return tuple(q[:2] / q[2] * scale)

    def dot(draw, at, r, **style):
        x, y = np.asarray(at) * scale
        draw.ellipse((x - r, y - r, x + r, y + r), **style)

    court = Image.new("RGB", size, "#f7f7f5")
    draw = ImageDraw.Draw(court)
    for a, b in LINES:
        draw.line([pixel(a), pixel(b)], fill="#c9c9c4", width=2)
    draw.line([pixel(NET[0]), pixel(NET[1])], fill="#8c8c86", width=3)
    for x, color, text in ((14, INK, "ball seen"), (112, None, "real ball, hidden"), (262, BLUE, "two flights"),
                           (366, ORANGE, "straight line")):
        if color:
            draw.ellipse((x, 14, x + 10, 24), fill=color)
        else:
            draw.ellipse((x, 14, x + 10, 24), outline=INK, width=2)
        draw.text((x + 16, 10), text, fill=INK, font=small)

    off = {name: np.hypot(*(guess - p)[gone].T) for name, guess in (("flights", flights), ("line", line))}
    pictures_out = []
    for now in range(len(t)):
        image = court.copy()
        draw = ImageDraw.Draw(image)
        for i in range(max(0, now - 16), now + 1):
            r = 5 if i == now else 3
            if gone[i]:
                dot(draw, line[i], r, fill=ORANGE)
                dot(draw, flights[i], r, fill=BLUE)
                dot(draw, p[i], r + 3, outline=INK, width=1)
            else:
                dot(draw, p[i], r, fill=INK)
        so_far = gone[: now + 1]
        if so_far.any():
            miss = {name: f"{values[: so_far.sum()].mean():.0f} px" for name, values in off.items()}
            text = f"average miss: two flights {miss['flights']}, straight line {miss['line']}"
            draw.text((14, size[1] - 28), text, fill=INK, font=font)
        pictures_out.append(image.quantize(32, dither=Image.Dither.NONE))
    rest = pictures_out[1:] + [pictures_out[-1]] * 12
    pictures_out[0].save(path, save_all=True, append_images=rest, duration=80, loop=0, optimize=True)
    print(path.name, f"{path.stat().st_size / 1e6:.1f} MB", {k: round(float(v.mean()), 1) for k, v in off.items()})


def main():
    chart(json.loads((ROOT / "docs" / "results.json").read_text()), ROOT / "docs" / "within-a-ball.svg")
    animation(np.load(ROOT / "data" / "ball.npz")["men"], ROOT / "docs" / "rally.gif", first_frame=509, pictures=130)


if __name__ == "__main__":
    main()

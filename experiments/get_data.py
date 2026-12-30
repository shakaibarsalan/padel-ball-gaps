"""Fetch the ball positions of PadelTracker100 (CC BY 4.0) and keep only what we need.

https://zenodo.org/records/17020011, 70 MB. No video is downloaded.
"""

import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

URL = "https://zenodo.org/records/17020011/files/labels.zip?download=1"
DATA = Path(__file__).parent.parent / "data"
MATCHES = {"women": "FinalF", "men": "FinalM"}


def ball_positions(coco):
    """COCO boxes -> one row per frame with the centre of the ball, NaN where it isn't visible."""
    number = {image["id"]: int(re.search(r"(\d+)\.\w+$", image["file_name"]).group(1)) for image in coco["images"]}
    xy = np.full((max(number.values()) + 1, 2), np.nan)
    for box in coco["annotations"]:
        x, y, w, h = box["bbox"]
        xy[number[box["image_id"]]] = x + w / 2, y + h / 2
    return xy


def main():
    DATA.mkdir(exist_ok=True)
    print("fetching", URL)
    with urllib.request.urlopen(URL, timeout=600) as answer:
        labels = zipfile.ZipFile(io.BytesIO(answer.read()))
    found = {}
    for name in labels.namelist():
        for match, code in MATCHES.items():
            file = Path(name).name
            if code in file and "ball" in file.lower() and file.endswith(".json") and not file.startswith("._"):
                found[match] = ball_positions(json.loads(labels.read(name)))
    np.savez_compressed(DATA / "ball.npz", **found)
    for match, xy in found.items():
        print(f"{match}: {len(xy)} frames, ball visible in {int((~np.isnan(xy[:, 0])).sum())}")


if __name__ == "__main__":
    main()

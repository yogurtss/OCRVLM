"""Controlled passages for testing spelling, insertions and deletions at two locations."""

from __future__ import annotations

import csv
import re
from collections import Counter
from itertools import product
from math import ceil, floor

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..config import digest, save
from ..metrics.behavior import distance
from ..metrics.printed_pairs import LETTERS, SCALE, raster, target
from .server import write_rows

FACES = {"pilot": ("cambria.ttc", "calibri.ttf"), "transfer": ("constan.ttf", "corbel.ttf")}
POINTS = 12
MIDDLE = (
    "They returned after a week away.",
    "There was no need to hurry.",
    "Nobody else had noticed it.",
    "Rain was expected overnight.",
    "The whole family came to see.",
    "It was a cold and windy day.",
    "A friend had taken a photograph.",
    "There were only a few people left.",
)


def anchors(line):
    left, right = line.split(" {} ")
    return LETTERS.findall(left)[-1], LETTERS.findall(right)[0]


def validate(records):
    seen = set()
    counts = Counter()
    for item in records:
        split = item["split"]
        normal, changed = item["word"], item["altered"]
        if split not in FACES or not all(re.fullmatch(r"[a-z]{4,}", w) for w in (normal, changed)):
            raise ValueError("Expected a pilot or transfer pair of lowercase words")
        if {normal, changed} & seen or distance(normal, changed) != 1:
            raise ValueError("Need disjoint spellings separated by one edit")
        seen.update((normal, changed))
        counts[split, len(changed) - len(normal)] += 1
        if anchors(item["first"]) == anchors(item["last"]):
            raise ValueError("Positions require different anchors")
    return counts


def render(item, font, middle, color):
    """Render each spelling in a fixed slot. Keep both flanks identical across all four pages."""
    em = POINTS * SCALE
    if font.size != em:
        raise ValueError("Incorrect size")
    pitch = ceil(1.55 * POINTS)
    labels = {"O": item["word"], "X": item["altered"]}
    width = max(font.getlength(word) for word in labels.values())
    lines = (item["first"], middle, item["last"])
    ends, starts, hints = [], [], []
    for line in (lines[0], lines[2]):
        left, right = line.split("{}")
        starts.append(em + font.getlength(left))
        ends.append(starts[-1] + width + font.getlength(right))
        hints.append(anchors(line))
    w = ceil((max(*ends, em + font.getlength(middle)) + em) / SCALE)
    # Use a whole extra pixel above the ascenders, including the antialias filter.
    page = Image.new("L", (w * SCALE, pitch * 3 * SCALE), 255)
    brush = ImageDraw.Draw(page)
    y = [(j * pitch + POINTS + 1) * SCALE for j in range(3)]
    brush.text((em, y[1]), middle, font=font, anchor="ls", fill=0)
    boxes = []
    for i, x in enumerate(starts):
        before, after = lines[2 * i].split("{}")
        brush.text((em, y[2 * i]), before, font=font, anchor="ls", fill=0)
        brush.text((x + width, y[2 * i]), after, font=font, anchor="ls", fill=0)
        boxes.append(
            (
                floor(x / SCALE) - 3,
                2 * i * pitch,
                ceil((x + width) / SCALE) + 3,
                (2 * i + 1) * pitch,
            )
        )

    results = {}
    for mode in ("OO", "OX", "XO", "XX"):
        text = [labels[v] for v in mode]
        gt = " ".join([lines[0].format(text[0]), middle, lines[2].format(text[1])])
        if [target(gt, hint) for hint in hints] != text:
            raise ValueError(f"Ambiguous target in {gt}")
        canvas = page.copy()
        for i, word in enumerate(text):
            origin = starts[i] + (width - font.getlength(word)) / 2
            ImageDraw.Draw(canvas).text((origin, y[2 * i]), word, font=font, anchor="ls", fill=0)
        results[mode] = (raster(canvas, color), gt, text)
    for a, b in product(results, repeat=2):
        for i, (x, t, r, d) in enumerate(boxes):
            delta = np.asarray(results[a][0])[t:d] != np.asarray(results[b][0])[t:d]
            if np.any(delta[:, :x]) or np.any(delta[:, r:]) or np.any(delta) != (a[i] != b[i]):
                raise ValueError("Intervention changed the wrong pixels")
        if not np.array_equal(*(np.asarray(results[k][0])[pitch : 2 * pitch] for k in (a, b))):
            raise ValueError("Middle line changed")
    return results, hints, boxes


def build(path, fonts, output):
    with path.open(encoding="utf8") as fp:
        records = list(csv.DictReader(fp, delimiter="\t"))
    counts = validate(records)
    if counts != Counter(
        {(s, step): n for s, n in [("pilot", 4), ("transfer", 16)] for step in (-1, 0, 1)}
    ):
        raise ValueError("Unbalanced spelling changes")
    seen = set()
    for split, names in FACES.items():
        rows = []
        for name, color in product(names, [True, False]):
            face = ImageFont.truetype(str(fonts / name), POINTS * SCALE)
            for i, item in enumerate(r for r in records if r["split"] == split):
                pages, hints, boxes = render(item, face, MIDDLE[i % len(MIDDLE)], color)
                for mode, (im, gt, targets) in pages.items():
                    group = f"{split}_{i:03d}"
                    key = f"{group}_{name}_{int(color)}_{mode}"
                    filename = f"{split}/{key}.png"
                    dest = output / filename
                    dest.parent.mkdir(exist_ok=True, parents=True)
                    im.save(dest)
                    sha = digest(dest)
                    if sha in seen:
                        raise ValueError("Repeated page within or between splits")
                    seen.add(sha)
                    rows.append(
                        {
                            "sample_id": key,
                            "group_id": group,
                            "source": "printed",
                            "split": split,
                            "image": filename,
                            "sha256": sha,
                            "gt": gt,
                            "targets": targets,
                            "boxes": boxes,
                            "mode": mode,
                            "anchors": hints,
                            "face": name,
                            "color": color,
                            "delta": len(item["altered"]) - len(item["word"]),
                        }
                    )
        out = output / (split + ".jsonl")
        write_rows(out, sorted(rows, key=lambda r: r["sha256"]))
        save(
            output / (split + ".inputs.json"),
            {
                "manifest": digest(out),
                "source": digest(path),
                "fonts": {name: digest(fonts / name) for name in names},
            },
        )
        print(split, len(rows), digest(out))

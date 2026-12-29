"""Naturally typeset one-off spellings under clean and degraded imaging."""

import csv
import re
from collections import Counter
from math import ceil

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ..config import digest, save
from ..metrics.behavior import distance
from ..metrics.printed_pairs import SCALE, raster, target
from .classical_pairs import anchors
from .server import write_rows

FONTS = ("trebuc.ttf", "verdana.ttf")
SIZE = 12


def paragraph(item, font, word, width):
    page = Image.new("L", (width * SCALE, 60 * SCALE), 255)
    pen = ImageDraw.Draw(page)
    lines = (item["first"], item["line"].format(word), item["last"])
    for i, line in enumerate(lines):
        pen.text((12 * SCALE, (14 + 20 * i) * SCALE), line, font=font, anchor="ls", fill=0)
    return raster(page, False).convert("L"), " ".join(lines)


def attenuate(im, seed):
    blur = np.asarray(im.filter(ImageFilter.GaussianBlur(0.65)), dtype=float)
    noise = np.random.default_rng(seed).normal(0, 4, blur.shape)
    gray = np.clip(np.rint(35 + 0.79 * blur + noise), 0, 255)
    return Image.fromarray(gray.astype(np.uint8))


def build(path, fonts, output):
    with path.open(encoding="utf8") as fp:
        items = list(csv.DictReader(fp, delimiter="\t"))
    earlier = path.with_name("classical_pairs.tsv")
    with earlier.open(encoding="utf8") as fp:
        previous = list(csv.DictReader(fp, delimiter="\t"))
    words = {r[k] for r in previous for k in ("word", "altered")}
    for item in items:
        a, b = item["word"], item["altered"]
        if (
            words.intersection((a, b))
            or distance(a, b) != 1
            or not re.fullmatch("[a-z]{4,} [a-z]{4,}", a + " " + b)
        ):
            raise ValueError("Repeated or invalid spelling pair")
        words.update((a, b))
    if Counter(len(r["altered"]) - len(r["word"]) for r in items) != {-1: 8, 0: 8, 1: 8}:
        raise ValueError("Unbalanced intervention")
    rows, seen = [], set()
    for name in FONTS:
        font = ImageFont.truetype(str(fonts / name), SIZE * SCALE)
        for i, item in enumerate(items):
            labels = {"O": item["word"], "X": item["altered"]}
            lines = [
                item["first"],
                item["last"],
                *(item["line"].format(x) for x in labels.values()),
            ]
            width = ceil(max(map(font.getlength, lines)) / SCALE) + 24
            hint = anchors(item["line"])
            for form, word in labels.items():
                im, gt = paragraph(item, font, word, width)
                if target(gt, hint) != word or gt.split().count(word) != 1:
                    raise ValueError("Ambiguous target")
                group = f"flow_{i:02d}"
                for condition, page in (("clear", im), ("blur", attenuate(im, 20261224 + i))):
                    key = f"{group}_{name}_{form}_{condition}"
                    file = output / "flow" / (key + ".png")
                    file.parent.mkdir(parents=True, exist_ok=True)
                    page.convert("RGB").save(file)
                    stamp = digest(file)
                    if stamp in seen:
                        raise ValueError("Repeated flow page")
                    seen.add(stamp)
                    rows.append(
                        {
                            "sample_id": key,
                            "group_id": group,
                            "split": "flow",
                            "source": "printed",
                            "image": str(file.relative_to(output)),
                            "sha256": stamp,
                            "gt": gt,
                            "targets": [word],
                            "anchors": [hint],
                            "color": False,
                            "face": name,
                            "condition": condition,
                            "mode": form,
                            "delta": len(item["altered"]) - len(item["word"]),
                        }
                    )
    manifest = output / "flow.jsonl"
    write_rows(manifest, sorted(rows, key=lambda r: r["sha256"]))
    save(
        output / "flow.inputs.json",
        {
            "manifest": digest(manifest),
            "source": digest(path),
            "fonts": {name: digest(fonts / name) for name in FONTS},
        },
    )
    print(len(rows), digest(manifest))

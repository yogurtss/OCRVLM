"""Contrast one printed Han character while keeping every surrounding pixel fixed."""

import csv
from itertools import product

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ..config import digest, save
from .server import write_rows

FACES = ("msyh.ttc", "Deng.ttf", "simfang.ttf")
SIZES = (14, 22)
SCALE = 6


def render(text, font, size, left, top):
    w = 2 * left + size * len(text) + 3
    h = 2 * top + size + 2
    image = Image.new("L", (w, h), 255)
    for i, char in enumerate(text):
        canvas = Image.new("L", (size * SCALE, h * SCALE), 255)
        draw = ImageDraw.Draw(canvas)
        x, y = size * SCALE // 2, (top + size * 0.5) * SCALE
        draw.text((x, y), char, fill=0, font=font, anchor="mm")
        cell = canvas.resize((size, h), Image.Resampling.LANCZOS)
        cell = cell.filter(ImageFilter.GaussianBlur(radius=0.4))
        image.paste(cell, (left + i * size, 0))
    return image.convert("RGB")


def build(path, fonts, output):
    with path.open(encoding="utf8") as fp:
        items = list(csv.DictReader(fp, delimiter="\t"))
    all_chars = "".join(r["normal"] + r["altered"] for r in items)
    if len(items) != 32 or len(set(all_chars)) != 2 * len(items):
        raise ValueError("Need 32 disjoint character pairs")
    all_chars.encode("gb2312")
    seen, rows = set(), []
    for name, size in product(FACES, SIZES):
        font = ImageFont.truetype(str(fonts / name), size * SCALE)
        for i, item in enumerate(items):
            left, top = 5 + i % 9, 5 + (i * 3) % 7
            at = item["sentence"].index("{}")
            pair = []
            for form in ("normal", "altered"):
                w = item[form]
                if len(w) != 1 or w in item["sentence"]:
                    raise ValueError("Ambiguous intervention")
                text = item["sentence"].format(w)
                text.encode("gb2312")
                group = f"hanzi_{i:02d}"
                key = f"{group}_{name}_{size}_{form}"
                image = render(text, font, size, left, top)
                pair.append(np.asarray(image))
                file = output / "hanzi" / (key + ".png")
                file.parent.mkdir(parents=True, exist_ok=True)
                image.save(file)
                h = digest(file)
                if h in seen:
                    raise ValueError("Repeated image")
                seen.add(h)
                rows.append(
                    {
                        "sample_id": key,
                        "group_id": group,
                        "source": "hanzi",
                        "split": "hanzi",
                        "image": str(file.relative_to(output)),
                        "sha256": h,
                        "gt": text,
                        "face": name,
                        "size": size,
                        "form": form,
                        "at": at,
                    }
                )
            diff = (pair[0] != pair[1]).any(axis=(0, 2))
            flank = left + at * size
            if not diff.any() or diff[:flank].any() or diff[flank + size :].any():
                raise ValueError("Wrong changed region")
    out = output / "hanzi.jsonl"
    write_rows(out, sorted(rows, key=lambda r: r["sha256"]))
    save(
        output / "hanzi.inputs.json",
        {
            "source": digest(path),
            "manifest": digest(out),
            "fonts": {name: digest(fonts / name) for name in FACES},
        },
    )
    print(len(rows), digest(out))

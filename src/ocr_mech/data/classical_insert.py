"""One occurrence of a new word, with or without an extra letter after a fixed position."""

import csv
from math import ceil

from PIL import ImageFont

from ..config import digest, save
from ..metrics.printed_pairs import SCALE, target
from .classical_flow import SIZE, paragraph
from .classical_pairs import anchors
from .server import write_rows

FACES = ("times.ttf", "bahnschrift.ttf")


def variants(word, i, extra):
    if (
        not 0 < i < len(word)
        or len(extra) != 1
        or extra in word[i - 1 : i + 1]
        or word[i] == word[i - 1]
    ):
        raise ValueError("Need an unambiguous insertion between two different letters")
    return {
        "normal": word,
        "repeat": word[:i] + word[i - 1] + word[i:],
        "other": word[:i] + extra + word[i:],
    }


def build(path, fonts, output):
    seen = set()
    for file in ("classical_pairs.tsv", "classical_flow.tsv"):
        with path.with_name(file).open(encoding="utf8") as fp:
            for item in csv.DictReader(fp, delimiter="\t"):
                seen.update([item["word"], item["altered"]])
    with path.open(encoding="utf8") as fp:
        items = list(csv.DictReader(fp, delimiter="\t"))
    if len(items) != 24:
        raise ValueError("Expected 24 words")
    rows = []
    for i, item in enumerate(items):
        values = variants(item["word"], int(item["locus"]), item["extra"])
        if seen.intersection(values.values()):
            raise ValueError("Repeated spelling")
        seen.update(values.values())
        item.update(first="I still remember that day.", last="That was many years ago.")
        hint = anchors(item["line"])
        for name in FACES:
            font = ImageFont.truetype(str(fonts / name), SIZE * SCALE)
            width = (
                ceil(
                    max(
                        font.getlength(line)
                        for line in (
                            item["first"],
                            item["last"],
                            *(item["line"].format(w) for w in values.values()),
                        )
                    )
                    / SCALE
                )
                + 24
            )
            for condition, word in values.items():
                page, gt = paragraph(item, font, word, width)
                if target(gt, hint) != word:
                    raise ValueError("Ambiguous target")
                group = f"insert_{i:02d}"
                key = f"{group}_{name}_{condition}"
                file = output / "insert" / (key + ".png")
                file.parent.mkdir(parents=True, exist_ok=True)
                page.convert("RGB").save(file)
                rows.append(
                    {
                        "sample_id": key,
                        "group_id": group,
                        "source": "printed",
                        "split": "insert",
                        "image": str(file.relative_to(output)),
                        "gt": gt,
                        "sha256": digest(file),
                        "face": name,
                        "color": False,
                        "anchors": [hint],
                        "targets": [word],
                        "condition": condition,
                        "delta": int(condition != "normal"),
                        "mode": "O" if condition == "normal" else "X",
                    }
                )
    if len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("Duplicate insert image")
    manifest = output / "insert.jsonl"
    write_rows(manifest, sorted(rows, key=lambda r: r["sha256"]))
    save(
        output / "insert.inputs.json",
        {
            "manifest": digest(manifest),
            "source": digest(path),
            "fonts": {name: digest(fonts / name) for name in FACES},
        },
    )
    print(len(rows), digest(manifest))

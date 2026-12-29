#!/usr/bin/env python3
"""Reserve new spellings and disjoint FUNSD crops using the existing sampler."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from build_word_recheck import LOCK as PARENT, SHA256, SUITES
from probe_word_agreement import roster
from ocr_mech.config import digest, read
from ocr_mech.data.faithful_words import make
from ocr_mech.data.server import write_rows
from ocr_mech.data.word_recheck import candidates
from ocr_mech.interventions.word_views import compact


LOCK = PARENT.with_name("case_controls.lock.json")
NAME = "case_controls"


def build(bench, archive):
    taken = defaultdict(list)
    used, pixels = set(), set()
    for suite in (*SUITES, "extra_form"):
        for row in roster(bench, suite):
            for key in ["gt", "alternative"]:
                if row.get(key):
                    used.add(compact(row[key]).lower())
            pixels.add(row["pixel_sha256"])
            if suite in ("controls", "extra_form"):
                taken[row["group_id"]].append(row["meta"]["page_box"])
    prefix = "dataset/training_data/"
    with ZipFile(archive) as z:
        pages = sorted(p for p in z.namelist() if p.startswith(prefix + "annotations/")
                       and p.endswith(".json"))
        if len(pages) != 149 or len(taken) != 149:
            raise ValueError("Changed page roster")
        for name in pages:
            page = Path(name).stem
            group = "funsd_" + page.split("_")[0]
            if group not in taken:
                raise ValueError("Unexpected form")
            words = [w for f in json.loads(z.read(name))["form"] for w in f["words"]
                     if w["text"].isascii() and w["text"].isalpha() and w["text"].lower() not in used]
            with Image.open(BytesIO(z.read(prefix + "images/" + page + ".png"))) as source:
                selections = candidates(page, source.size, words, taken[group])
                for j, (kind, box, text) in enumerate(selections):
                    if kind != "letters":
                        raise ValueError("Unexpected punctuation")
                    image = source.crop(box).convert("RGB")
                    code = sha256(image.tobytes()).hexdigest()
                    if text.lower() in used or code in pixels:
                        continue
                    used.add(text.lower())
                    pixels.add(code)
                    yield make(bench, image, f"case_{page}_{j}", group, text, None, kind,
                               page_box=list(box))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    p.add_argument("--archive", type=Path, default=Path("runs/tri_audit/funsd.zip"))
    p.add_argument("--freeze", action="store_true")
    args = p.parse_args()
    if digest(args.archive) != SHA256 or read(PARENT)["archive"] != SHA256:
        raise ValueError("Changed FUNSD source")
    if args.freeze and LOCK.exists():
        raise FileExistsError(LOCK)
    rows = list(build(args.bench, args.archive))
    path = args.bench / "word_regions" / (NAME + ".jsonl")
    if not rows or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Repeated or missing input")
    write_rows(path, rows)
    record = dict(parent=digest(PARENT), file=digest(path), archive=SHA256, n=len(rows),
                  groups=len({r["group_id"] for r in rows}))
    if args.freeze:
        with LOCK.open("x") as f:
            f.write(json.dumps(record, indent=2) + "\n")
    elif record != read(LOCK):
        raise ValueError("Word selection changed")
    print(record)

"""Extra word controls on the same FUNSD training pages, without reusing input boxes."""

from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile

from PIL import Image

from .faithful_words import make
from .server import read_rows
from .word_controls import overlap


def candidates(page, size, words, previous):
    """Keep letters and punctuation separate. Choose no more than two letters and one mixed field."""
    entries = {}
    for word in words:
        x, y, right, bottom = word["box"]
        if not (0 <= x < right <= size[0] and 0 <= y < bottom <= size[1]):
            continue
        if right - x < 8 or bottom - y < 10:
            continue
        text = word["text"]
        if re.fullmatch("[A-Za-z]{4,18}", text):
            kind = "letters"
        elif (re.fullmatch("[!-~]{4,18}", text) and sum(k.isalpha() for k in text) >= 3
              and any(not k.isalnum() for k in text)):
            kind = "punctuation"
        else:
            continue
        box = (max(0, x - 2), max(0, y - 2), min(size[0], right + 2), min(size[1], bottom + 2))
        if any(overlap(box, v) for v in previous):
            continue
        key = sha256(f"word-recheck/20261227/{page}/{box}".encode()).hexdigest()
        entries.setdefault(key, set()).add((kind, text, box))
    remaining = dict(letters=2, punctuation=1)
    used = []
    for key in sorted(entries):
        if len(entries[key]) != 1:
            continue
        kind, text, box = next(iter(entries[key]))
        if remaining[kind] and not any(overlap(box, v) for v in used):
            remaining[kind] -= 1
            used.append(box)
            yield kind, box, text


def build(root, archive, prior):
    used = defaultdict(list)
    seen = set()
    for name in prior:
        for r in read_rows(root / "word_regions" / (name + ".jsonl")):
            seen.add(r["pixel_sha256"])
            if name == "controls":
                used[r["group_id"]].append(r["meta"]["page_box"])
    prefix = "dataset/training_data/"
    with ZipFile(archive) as z:
        pages = sorted(p for p in z.namelist() if p.startswith(prefix + "annotations/")
                       and p.endswith(".json"))
        if len(used) != 149 or len(pages) != len(used):
            raise ValueError("Expected the original 149 FUNSD train pages")
        for name in pages:
            page = Path(name).stem
            group = "funsd_" + page.split("_")[0]
            if group not in used:
                raise ValueError("Unexpected form")
            words = [w for field in json.loads(z.read(name))["form"] for w in field["words"]]
            with Image.open(BytesIO(z.read(prefix + "images/" + page + ".png"))) as source:
                for j, (kind, box, text) in enumerate(candidates(page, source.size, words, used[group])):
                    image = source.crop(box).convert("RGB")
                    code = sha256(image.tobytes()).hexdigest()
                    if code in seen:
                        continue
                    seen.add(code)
                    yield make(root, image, f"extra_form_{page}_{j}", group, text, None, kind,
                               page_box=list(box))

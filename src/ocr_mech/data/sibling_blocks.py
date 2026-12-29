"""Expand the existing 124 extra word crops to strips, retaining disjoint regions only."""

from collections import Counter, defaultdict
from hashlib import sha256
import json

from PIL import Image

from .faithful_words import GROUPS
from .server import read_rows
from .word_controls import overlap
from ..config import digest, read


def within(box, parent):
    a, b, c, d = box
    return parent[0] <= a < c <= parent[2] and parent[1] <= b < d <= parent[3]


def refusal(crop, historic, kept, page_changes):
    box = crop["crop_box"]
    if any(overlap(box, b) for b in historic):
        return "historic"
    if any(overlap(box, b) for b in kept):
        return "kept"
    x, y, _, _ = box
    annotations = []
    for span in crop["spans"]:
        a, b, c, d = span["bbox_crop"]
        target = (a + x, b + y, c + x, d + y)
        if not within(target, box):
            return "outside"
        annotations.append((target, span["visible"], span["prior"]))
    included = [v for v in page_changes if overlap(box, v[0])]
    if not annotations or Counter(included) != Counter(annotations):
        return "other"
    return ""


def inputs(root, lock):
    word_lock = lock.with_name("word_regions.lock.json")
    extra = read(lock)
    if extra["parent"] != digest(word_lock):
        raise ValueError("Unexpected parent scope")
    prior = read(word_lock)["inputs"]
    boxes = defaultdict(list)
    for name in ("development", "regression", "repeat"):
        for relative in GROUPS[name]:
            if digest(root / relative) != prior[relative]:
                raise ValueError("Historical paragraph roster changed")
            for r in read_rows(root / relative):
                if r["source"] == "chaos_bench_block":
                    boxes[r["group_id"]].append(r["meta"]["crop_box"])
    source = root / "word_regions/siblings.jsonl"
    if digest(source) != extra["sets"]["siblings"]["digest"]:
        raise ValueError("Changed word roster")
    targets = defaultdict(dict)
    for r in read_rows(source):
        key = r["group_id"]
        if key not in boxes:
            raise ValueError("Not an already selected page")
        name = tuple(r["meta"]["page_box"]), r["gt"], r["alternative"]
        targets[key][name] = r["pixel_sha256"]
    if len(targets) != 98 or sum(map(len, targets.values())) != 124:
        raise ValueError("Missing sibling boxes")
    return targets, boxes


def build(root, lock, get_strips):
    targets, history = inputs(root, lock)
    folder = root / "raw/CHAOS-Bench/CHAOS-Bench"
    pages = folder / "CHAOS-Bench.jsonl"
    destination = root / "sibling_blocks"
    destination.mkdir(exist_ok=True)
    counts, seen, hashes = Counter(), set(), set()
    result = []
    for line in pages.read_text().splitlines():
        page = json.loads(line)
        group = "chaos_" + page["data_id"]
        if group not in targets:
            continue
        kept, changes, selected = [], [], []
        image = folder / page["image"]
        with Image.open(image) as f:
            for label in page["change"]:
                box = tuple(round(t * f.size[i % 2] / 1000) for i, t in enumerate(label["bbox"]))
                signature = box, label["ocr_ans"], label["origin_ans"]
                changes.append(signature)
                if signature not in targets[group]:
                    continue
                pixels = f.crop(box).convert("RGB").tobytes()
                if sha256(pixels).hexdigest() != targets[group][signature]:
                    raise ValueError("Page pixels differ from the original word observation")
                selected.append(label)
            if len(selected) != len(targets[group]) or group in seen:
                raise ValueError("Unexpected page annotations")
            seen.add(group)
            for crop in get_strips(image, page["data_id"], selected):
                reason = refusal(crop, history[group], kept, changes)
                if reason:
                    counts[reason] += len(crop["spans"])
                    continue
                box = crop["crop_box"]
                block = f.crop(box).convert("RGB")
                pixels = sha256(block.tobytes()).hexdigest()
                if pixels in hashes:
                    raise ValueError("Repeated paragraph pixels")
                kept.append(box)
                hashes.add(pixels)
                key = f"extra_{group}_s{crop['strip_idx']}"
                output = destination / (key + ".png")
                block.save(output)
                result.append(dict(
                    sample_id=key, group_id=group, source="chaos_bench_block", task="text",
                    granularity="block", image=str(output.relative_to(root)), gt="",
                    spans=crop["spans"], meta=dict(crop_box=box), pixel_sha256=pixels,
                ))
    n = sum(len(r["spans"]) for r in result)
    if seen != targets.keys() or n + sum(counts.values()) != 124 or not result:
        raise ValueError("Incomplete sibling strip audit")
    return result, dict(counts)

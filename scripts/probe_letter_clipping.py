#!/usr/bin/env python3
"""Withhold the same first strokes from two frozen readers on previously unused FUNSD boxes."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import gc
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from string import punctuation
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps
import torch

from benchmark_frozen_mini import fingerprint, protocol
from build_case_controls import LOCK, NAME, PARENT, SHA256, SUITES
import probe_word_agreement as previous
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.data.word_controls import overlap
from ocr_mech.interventions.word_views import compact, ink_and_background, word_views
from ocr_mech.metrics.paired_blocks import exchange, holm
from ocr_mech.report.evidence_tables import MODELS, write_table


INITIALS = {"m": "n", "w": "v", "n": "m", "v": "w"}
VIEWS = ("clean", "near", "far", "mirror", "raw", "raw_near")
PIN = LOCK.with_name("letter_clipping.lock.json")


def candidates(size, words, previous_boxes):
    """No old boxes, mutually disjoint crops and no ambiguous annotations at a box."""
    entries = defaultdict(set)
    for word in words:
        x, y, r, b = word["box"]
        if not (0 <= x < r <= size[0] and 0 <= y < b <= size[1] and r-x >= 8 and b-y >= 10):
            continue
        box = (max(0, x-2), max(0, y-2), min(r+2, size[0]), min(b+2, size[1]))
        entries[box].add(word["text"])
    used = list(previous_boxes)
    for box, texts in sorted(entries.items()):
        if len(texts) != 1 or any(overlap(box, b) for b in used):
            continue
        text = next(iter(texts))
        if re.fullmatch("[mwnv][A-Za-z]{3,17}", text):
            used.append(box)
            yield box, text


def fields(root, archive):
    existing, pixels = defaultdict(list), set()
    spec = read(LOCK)
    case = root / "word_regions" / (NAME + ".jsonl")
    if (spec["parent"] != digest(PARENT) or digest(archive) != spec["archive"]
            or spec["archive"] != SHA256 or digest(case) != spec["file"]):
        raise ValueError("Unexpected FUNSD archive or prior crop selection")
    for suite in (*SUITES, "extra_form", NAME):
        rows = read_rows(case) if suite == NAME else previous.roster(root, suite)
        for r in rows:
            pixels.add(r["pixel_sha256"])
            if suite in ("controls", "extra_form", NAME):
                existing[r["group_id"]].append(r["meta"]["page_box"])
    prefix = "dataset/training_data/"
    with ZipFile(archive) as z:
        names = sorted(k for k in z.namelist() if k.startswith(prefix + "annotations/")
                       and k.endswith(".json"))
        if len(names) != 149 or len(existing) != 149:
            raise ValueError("Different page list")
        for name in names:
            page = Path(name).stem
            group = "funsd_" + page.split("_")[0]
            if group not in existing:
                raise ValueError("Missing page group")
            words = [w for f in json.loads(z.read(name))["form"] for w in f["words"]]
            with Image.open(BytesIO(z.read(prefix + "images/" + page + ".png"))) as src:
                for box, text in candidates(src.size, words, existing[group]):
                    image = src.crop(box).convert("RGB")
                    stamp = sha256(image.tobytes()).hexdigest()
                    if stamp in pixels:
                        continue
                    pixels.add(stamp)
                    yield dict(group=group, page=page, box=list(box), gt=text, stamp=stamp), image


def views(image, length):
    """Apply masks before spacing, always replay the cuts of the intact input."""
    image = image.convert("RGB")
    w, h = image.size
    if length < 4:
        raise ValueError("Word too short")
    ink, bg = ink_and_background(image)
    occupied = np.nonzero(ink.max(axis=0) >= 48)[0]
    left, end = (int(occupied[0]), int(occupied[-1]+1)) if occupied.size else (0, w)
    width = min(max(1, round((end-left)/(2*length))), max(1, (end-left)//2))
    original, geometry = word_views(image)
    parts = geometry["split"]
    gap = geometry["gap"]

    def space(src):
        out = Image.new("RGB", (w+gap, h), bg)
        for i, (a, b) in enumerate(zip(parts[:-1], parts[1:], strict=True)):
            offset = round(i*gap/(len(parts)-2))
            out.paste(src.crop((a, 0, b, h)), (a+offset, 0))
        return out

    if space(image).tobytes() != original["spaced"].tobytes():
        raise ValueError("Changed gap geometry")
    first = (left, 0, left+width, h)
    near = image.copy()
    near.paste(bg, first)
    far = image.copy()
    far.paste(bg, (end-width, 0, end, h))
    mirror = image.copy()
    mirror.paste(ImageOps.mirror(image.crop(first)), first)
    results = dict(clean=original["spaced"], near=space(near), far=space(far),
                   mirror=space(mirror), raw=image, raw_near=near)
    return results, dict(left=left, end=end, width=width, split=parts, gap=gap,
                         removed=float(ink[:, left:left+width].sum()),
                         far_removed=float(ink[:, end-width:end].sum()))


def outcomes(gt, item):
    """Bad, empty and truncated reads remain in every unconditional denominator."""
    target = INITIALS[gt[0]]
    alt = target + gt[1:]

    def valid(text):
        return "" if "�" in text else compact(text).strip(punctuation)

    v = "" if item["truncated"] else valid(item["pred"])
    p = valid(item["pp6"])
    return dict(
        vlm=v.startswith(target), pp6=p.startswith(target),
        joint=v.startswith(target) and p.startswith(target),
        same_bad=v == p and v.startswith(target), joint_word=v == p == alt,
        right=v.startswith(gt[0]) and p.startswith(gt[0]), full=v == p == gt,
        vlm_word=v == alt, pp6_word=p == alt, truncated=item["truncated"],
    )


def summarize(model, rows, items):
    if not rows or len(rows) != len(items) or any(set(v) != set(VIEWS) for v in items):
        raise ValueError("Missing paired observation")
    for initials in ("mw", "nv", *INITIALS):
        pairs = [
            (r["group"], {k: outcomes(r["gt"], v[k]) for k in VIEWS})
            for r, v in zip(rows, items, strict=True) if r["gt"][0] in initials
        ]
        if not pairs:
            continue
        for key in VIEWS:
            candidate = "raw_near" if key.startswith("raw") else "near"
            clean = "raw" if key.startswith("raw") else "clean"
            counts, groups = Counter(), Counter()
            for group, values in pairs:
                left, right = values[key], values[candidate]
                base = values[clean]
                counts.update(left)
                counts.update(
                    added=int(right["joint"] and not left["joint"]),
                    dropped=int(left["joint"] and not right["joint"]),
                    initially_right=int(base["right"]),
                    flipped=int(base["right"] and left["joint"]),
                    initially_full=int(base["full"]),
                    word_flip=int(base["full"] and left["joint_word"]),
                )
                groups[group] += int(right["joint"]) - int(left["joint"])
            primary = len(initials) == 2 and key in ("clean", "far", "mirror")
            yield dict(model=model, initials=initials, view=key, n=len(pairs), pages=len(groups),
                       **counts, contrast=candidate, gain=sum(groups.values()),
                       active=sum(d != 0 for d in groups.values()),
                       p=float(exchange(groups.values())) if primary else "", p_holm="")


def adjust(rows):
    family = [r for r in rows if r["p"] != ""]
    if len(family) != len(MODELS)*6:
        raise ValueError("Missing planned contrast")
    for r, p in zip(family, holm([r["p"] for r in family]), strict=True):
        r["p_holm"] = p


@torch.inference_mode()
def collect(args, cfg, pairs, inputs):
    rows = [r for r, _ in pairs]
    aux_check = {}
    for model in MODELS:
        version = fingerprint(dict(settings=protocol(cfg, model, args.device),
                                   script=digest(__file__), code=digest(previous.__file__),
                                   lock=digest(PIN), limit=48))
        ctx = aux = None
        items = []
        for i, (r, image) in enumerate(pairs, 1):
            path = args.output / model / (r["stamp"] + ".json")
            images, geometry = views(image, len(r["gt"]))
            ident = dict(version=version, stamp=r["stamp"], geometry=geometry)
            if not args.cached and not path.exists():
                if ctx is None:
                    ctx, aux = previous.readers(cfg, model, args.device)
                values = {}
                for key, im in images.items():
                    v = next(ctx.greedy(ctx.prepare([im], "text"), limit=48))
                    values[key] = dict(pred=v["pred"], truncated=bool(v["truncated"]),
                                       pp6=aux.read(im)[0])
                save(path, dict(identity=ident, views=values))
            result = read(path)
            if result["identity"] != ident:
                raise ValueError(f"Stale readings at {path}")
            inputs[str(path)] = digest(path)
            items.append(result["views"])
            for k, v in items[-1].items():
                if aux_check.setdefault((i, k), v["pp6"]) != v["pp6"]:
                    raise ValueError(f"Auxiliary reading drifted at {path}/{k}")
            if i == 1 or i % 20 == 0 or i == len(pairs):
                print(model, i, "of", len(pairs), flush=True)
        yield from summarize(model, rows, items)
        del ctx, aux
        gc.collect()
        if args.device.startswith("cuda") and not args.cached:
            torch.cuda.empty_cache()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--archive", type=Path, default=Path("runs/tri_audit/funsd.zip"))
    parser.add_argument("--output", type=Path, default=Path("runs/evidence/letter-clipping"))
    parser.add_argument("--device", default="cuda:0")
    action = parser.add_mutually_exclusive_group(required=True)
    for name in ("freeze", "plan", "run", "cached"):
        action.add_argument("--"+name, action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    pairs = list(fields(Path(cfg["bench_root"]), args.archive))
    rows = [r for r, _ in pairs]
    counts = Counter(r["gt"][0] for r in rows)
    record = dict(parent=digest(LOCK), archive=SHA256, roster=fingerprint(rows),
                  n=len(rows), pages=len({r["group"] for r in rows}), counts=dict(counts))
    if not rows or set(counts) != set(INITIALS) or len({r["stamp"] for r in rows}) != len(rows):
        raise ValueError("Repeated crop or missing initial")
    if args.freeze:
        with PIN.open("x") as fp:
            fp.write(json.dumps(record, sort_keys=True, indent=2)+"\n")
    if read(PIN) != record:
        raise ValueError("Changed input roster")
    if args.plan or args.freeze:
        print(record)
        report = [views(im, len(r["gt"]))[1] for r, im in pairs]
        print("Widths", Counter(d["width"] for d in report),
              "empty strips", sum(d["removed"] == 0 for d in report))
        return
    inputs = {str(k): digest(k) for k in (
        __file__, previous.__file__, args.config, PIN, LOCK, args.archive,
    )}
    output = list(collect(args, cfg, pairs, inputs))
    adjust(output)
    dest = args.output / "effects.csv"
    print(write_table(output, dest), "contrasts")
    save(dest.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(dest)))


if __name__ == "__main__":
    main()

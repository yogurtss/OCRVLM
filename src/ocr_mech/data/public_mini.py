"""Select real, annotated OmniDocBench blocks before looking at predictions."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from pathlib import Path

from PIL import Image

from ..metrics.table_teds import parse_table_tree
from .omnidoc16 import FIELDS, document_id
from .server import read_rows

PROMPTS = {task: prompt for task, _, prompt in FIELDS.values()}


def excluded_pages(pages, files):
    used = set()
    for file in files:
        rows = read_rows(file)
        if not rows:
            raise ValueError(f"Empty exclusions: {file}")
        used.update(
            document_id(r["group_id"]) for r in rows if r["group_id"].startswith("omnidoc_")
        )
    return [
        i for i, page in enumerate(pages) if document_id(page["page_info"]["image_path"]) in used
    ]


def stratum(block, source):
    """Return (task, slice, label). Lengths are independent of model tokenization."""
    cat = block["category_type"]
    if cat == "table":
        gt = (block.get("html") or "").strip()
        rows = parse_table_tree(gt).children
        cells = [c for r in rows for c in r.children]
        if not 6 <= len(cells) <= 120 or len(rows) < 2 or len(gt) > 4000:
            return
        if any(c.rowspan > 1 or c.colspan > 1 for c in cells):
            return "table", "span", gt
        if len(cells) <= 36 and len(gt) <= 900:
            return "table", "simple", gt
    elif cat == "equation_isolated":
        gt = (block.get("latex") or "").strip()
        s = re.sub(r"\s+", "", gt.strip("$"))
        if 70 <= len(s) <= 300 and re.search(r"[_^]|\\(?:frac|begin|sqrt)", s):
            return "formula", "complex", gt
        if 6 <= len(s) <= 48 and r"\begin" not in s and s.count(r"\frac") <= 1:
            return "formula", "simple", gt
    elif cat == "text_block":
        gt = (block.get("text") or "").strip()
        if any(t in gt for t in ("$", "\\", "<", "�")):
            return
        if source not in ("note", "historical_document"):
            if (
                45 <= len(gt) <= 300
                and len(re.findall("[a-zA-Z]", gt)) >= 4
                and len(re.findall("[一-龥]", gt)) >= 6
            ):
                return "text", "mixed", gt
            if 60 <= len(gt) <= 350 and len(re.findall(r"\d", gt)) >= 6:
                return "text", "numbers", gt
            if 25 <= len(gt) <= 90 and not re.search(r"\d", gt):
                return "text", "simple", gt


def rectangle(poly, width, height, pad=4):
    if not poly or len(poly) != 8:
        return
    x, y = poly[::2], poly[1::2]
    if min(x) < -1 or min(y) < -1 or max(x) > width + 1 or max(y) > height + 1:
        return
    if max(x) - min(x) < 25 or max(y) - min(y) < 15:
        return
    return [
        max(0, int(min(x)) - pad),
        max(0, int(min(y)) - pad),
        min(width, round(max(x)) + pad),
        min(height, round(max(y)) + pad),
    ]


def candidates(pages, excluded):
    pools = defaultdict(list)
    for i, page in enumerate(pages):
        if i in excluded:
            continue
        info = page["page_info"]
        name = info["image_path"]
        attr = info["page_attribute"]
        group = document_id(name)
        for j, block in enumerate(page["layout_dets"]):
            if block.get("ignore"):
                continue
            match = stratum(block, attr["data_source"])
            box = rectangle(block.get("poly"), info["width"], info["height"])
            if not match or not box:
                continue
            task, kind, gt = match
            sid = f"odb_{i:04}_{j:03}"
            pools[f"{task}.{kind}"].append(
                dict(
                    sample_id=sid,
                    task=task,
                    source="omnidocbench_block",
                    group_id=group,
                    quadrant="Q2_normal_clear",
                    granularity="block",
                    prompt=PROMPTS[task],
                    lang=attr["language"],
                    gt=gt,
                    spans=[],
                    stratum=kind,
                    tier="simple" if kind == "simple" else "target",
                    image=f"public_mini/crops/{sid}.png",
                    meta=dict(
                        parent_page=name,
                        bbox=box,
                        page_index=i,
                        block_index=j,
                        data_source=attr["data_source"],
                        subset=attr.get("subset"),
                    ),
                )
            )
    return pools


def select(pools, quotas, seed):
    """Sample groups uniformly by hash, then one eligible block. Never split a group."""
    result = {"dev": [], "test": []}
    used_groups, used_text = set(), set()

    def rank(s):
        return hashlib.sha256(f"{seed}/{s}".encode()).digest()

    for key, sizes in quotas.items():
        pool = sorted(pools.get(key, []), key=lambda r: (rank(r["group_id"]), rank(r["sample_id"])))
        for split, n in zip(result, sizes, strict=True):
            count = 0
            for row in pool:
                normalized = re.sub(r"\s+", "", row["gt"])
                if count == n:
                    break
                if row["group_id"] in used_groups or normalized in used_text:
                    continue
                used_groups.add(row["group_id"])
                used_text.add(normalized)
                result[split].append(dict(row, split=split))
                count += 1
            if count != n:
                raise ValueError(f"Insufficient groups in {key}/{split}: {count}/{n}")
    return result


def crop(row, page, image, root):
    info = page["page_info"]
    with Image.open(image) as im:
        if im.size != (info["width"], info["height"]):
            raise ValueError(f"Unexpected resolution for {image}: {im.size}")
        block = im.crop(row["meta"]["bbox"]).convert("RGB")
        out = Path(root) / row["image"]
        out.parent.mkdir(parents=True, exist_ok=True)
        block.save(out)
        row["pixel_sha256"] = hashlib.sha256(block.tobytes()).hexdigest()

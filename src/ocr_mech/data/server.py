"""Benchmark checks and small, locally rendered context suites."""

from collections import defaultdict
from itertools import chain
import json


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".jsonl.tmp")
    with temp.open("w", encoding="utf8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=stream)
    temp.replace(path)


def read_rows(path):
    with path.open(encoding="utf8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    ids = [r["sample_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate sample IDs in {path}")
    return rows


def render_suite(path, root, kind):
    from .context_pairs import quartets, formula_stress

    if kind not in ("smoke", "context"):
        raise ValueError(kind)
    images_dir = path.parent / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for rows, images in chain(quartets(), formula_stress()):
        first = rows[0]
        if kind == "smoke":
            if first["family"] != 0 or first["style"] != "clear" or first["repeat"] > 1:
                continue
            if first["kind"] not in ("ocr", "rowspan", "script"):
                continue
        elif first["split"] != "transfer" or first["kind"] not in ("nested", "rowspan"):
            continue
        for row, image in zip(rows, images, strict=True):
            file = images_dir / f"{row['id']}.png"
            image.save(file)
            records.append(
                dict(
                    row,
                    sample_id=row["id"],
                    group_id=row["group"],
                    image=str(file.relative_to(root)),
                    source="context_" + row["kind"],
                    lang="en" if row["task"] == "formula" else "zh",
                    quadrant="Q2_normal_clear" if row["style"] == "clear" else "Q3_degraded_normal",
                )
            )
    write_rows(path, records)


def validate_manifest(path, root, excludes, check_images=True):
    rows = read_rows(path)
    if not rows:
        raise ValueError(f"Empty manifest {path}")
    groups, images = set(), set()
    for file in excludes:
        other = read_rows(file)
        if not other:
            raise ValueError(f"Empty exclusion file {file}")
        groups.update(r["group_id"] for r in other)
        images.update((root / r["image"]).resolve() for r in other)
    for row in rows:
        sid = row["sample_id"]
        image = (root / row["image"]).resolve()
        if not sid or not row["group_id"] or not row["source"]:
            raise ValueError(f"Missing identifiers in {path}")
        if row["group_id"] in groups or image in images:
            raise ValueError(f"Split overlap in {path}: {sid}")
        if check_images and not image.is_file():
            raise FileNotFoundError(f"{sid}: {image}")
        if row["task"] not in ("text", "table", "formula", "document"):
            raise ValueError(f"Unknown task for {sid}")
        if row["quadrant"] not in ("Q1_faithful", "Q2_normal_clear", "Q3_degraded_normal"):
            raise ValueError(f"Unknown quadrant for {sid}")
        if not row.get("gt") and not (row["quadrant"] == "Q1_faithful" and row.get("spans")):
            raise ValueError(f"Missing annotation for {sid}")
    return rows


def limit_per_task(rows, limit):
    if not limit:
        return rows
    seen = defaultdict(int)
    selected = []
    for row in rows:
        task = row["task"]
        if seen[task] < limit:
            selected.append(row)
            seen[task] += 1
    return selected

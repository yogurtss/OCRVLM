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
    return validate_rows(read_rows(path), path, root, excludes, check_images)


def validate_rows(rows, path, root, excludes, check_images=True, normalize_group=None):
    if not rows:
        raise ValueError(f"Empty manifest {path}")
    groups, images = set(), set()
    for file in excludes:
        other = read_rows(file)
        if not other:
            raise ValueError(f"Empty exclusion file {file}")
        groups.update(
            normalize_group(r["group_id"]) if normalize_group else r["group_id"] for r in other
        )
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


def check_ratio(value, allow_zero=False):
    """Accept YAML numbers and expanded environment variables."""
    ratio = float(value)
    if isinstance(value, bool) or not 0 <= ratio <= 1 or (ratio == 0 and not allow_zero):
        raise ValueError(f"Invalid sampling ratio: {value!r}")
    return ratio


def sample_groups(rows, seed, ratio=1.0, source_ratios=None):
    """Subsample complete groups, deterministically and independently of manifest order."""
    from hashlib import sha256
    from math import ceil
    from decimal import Decimal

    ratio = check_ratio(ratio)
    rates = {key: check_ratio(value, True) for key, value in (source_ratios or {}).items()}
    if not rows:
        raise ValueError("No eligible rows to sample")
    if ratio == 1 and not rates:
        return rows
    sources = defaultdict(set)
    for row in rows:
        sources[row["group_id"]].add(row["source"])
    unknown = rates.keys() - {row["source"] for row in rows}
    if unknown:
        raise ValueError(f"Unknown sampling sources: {sorted(unknown)}")

    def ranked(groups, fraction, source_filter=False):
        def key(group):
            key_data = [seed, group]
            if source_filter:
                key_data.append("source")
            return sha256(json.dumps(key_data).encode()).digest()

        return sorted(groups, key=key)[: ceil(len(groups) * Decimal(str(fraction)))]

    # Paired clear and camera pages can have distinct source labels.
    buckets = defaultdict(list)
    for group, labels in sources.items():
        overrides = tuple(sorted(rates.keys() & labels))
        if len({rates[label] for label in overrides}) > 1:
            raise ValueError(f"Conflicting source ratios for paired group {group}: {overrides}")
        buckets[overrides].append(group)
    candidates = []
    for labels, groups in buckets.items():
        candidates.extend(
            ranked(groups, rates[labels[0]], source_filter=True) if labels else groups
        )
    selected = set(ranked(candidates, ratio))
    if not selected:
        raise ValueError("Sampling removed all groups")
    return [row for row in rows if row["group_id"] in selected]


def composition(rows):
    from collections import Counter

    return dict(
        rows=len(rows),
        groups=len({row["group_id"] for row in rows}),
        tasks=dict(Counter(r["task"] for r in rows)),
        sources=dict(Counter(r["source"] for r in rows)),
    )

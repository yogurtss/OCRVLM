"""Match first tokens on old single-line readings, then cross the surrounding rows."""

from collections import defaultdict
from hashlib import sha256
from itertools import combinations

from PIL import Image

from ..config import digest, read
from .server import read_rows

MODELS = ("paddle18", "paddle16", "ovis")
SOURCES = {
    "followup": ("center", "hwdb_followup", "evidence_lines", 6),
    "transfer": ("transfer", "hwdb_test8", "line_transfer", 14),
}


def match(rows, tokens, n, seed=20261227):
    """Use matched pairs from distinct blocks. Never use a result on a composed image."""
    buckets = defaultdict(list)
    for row in rows:
        key = row["sample_id"]
        if len(row["gt"]) >= 12 and all(t is not None for t in tokens[key]):
            buckets[(row["gt"][0], tokens[key])].append(row)
    edges = [
        (a, b)
        for bucket in buckets.values()
        for a, b in combinations(bucket, 2)
        if a["group_id"] != b["group_id"] and a["gt"][1] != b["gt"][1]
    ]

    def rank(pair):
        return sha256(f"{seed}/{pair[0]['sample_id']}/{pair[1]['sample_id']}".encode()).digest()

    def compatible(a, b):
        if a["gt"][0] == b["gt"][0]:
            return False
        return all(
            i != j for i, j in zip(tokens[a["sample_id"]], tokens[b["sample_id"]], strict=True)
        )

    available = sorted(edges, key=rank)
    out = []
    for _ in range(n):
        group = next(
            (
                (a, b, c, d)
                for i, (a, b) in enumerate(available)
                for c, d in available[i + 1:]
                if len({r["group_id"] for r in (a, b, c, d)}) == 4 and compatible(a, c)
            ),
            None,
        )
        if group is None:
            raise ValueError(f"Only {len(out)} disjoint quadruplets")
        used = {r["group_id"] for r in group}
        available = [pair for pair in available if not any(r["group_id"] in used for r in pair)]
        out.append(group)
    return out


def select(bench, root, name, lock_dir):
    folder, suite, protocol, n = SOURCES[name]
    manifest = bench / "evidence_lines" / f"{suite}.jsonl"
    spec = read(lock_dir / f"{protocol}.lock.json")
    if digest(manifest) != spec["manifests"][suite]:
        raise ValueError(f"Changed manifest {name}")
    rows = read_rows(manifest)
    ids = [r["sample_id"] for r in rows]
    tokens = {k: () for k in ids}
    for model in MODELS:
        original = read_rows(root / folder / suite / model / "baseline.jsonl")
        if len(original) != len(ids) or {r["sample_id"] for r in original} != set(ids):
            raise ValueError("Incomplete original first tokens")
        for r in original:
            tokens[r["sample_id"]] += (next(iter(r["token_ids"]), None),)
    eligible = []
    for r in rows:
        with Image.open(bench / r["image"]) as im:
            if 9 < im.width / im.height < 38:
                eligible.append(r)
    return match(eligible, tokens, n)

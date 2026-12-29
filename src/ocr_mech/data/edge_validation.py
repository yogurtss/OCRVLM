"""Select a fixed replication of the edge intervention without using transcripts."""

from hashlib import sha256

from PIL import Image

from ..config import digest
from ..interventions.edge_replay import two_rows
from .server import read_rows


def validation_pairs(bench, lock, n=32, seed=20261227):
    path = bench / "evidence_lines/hwdb_followup.jsonl"
    if digest(path) != lock["manifests"]["hwdb_followup"]:
        raise ValueError("Wrong follow-up manifest")
    rows = read_rows(path)

    def priority(row):
        return sha256(f"replication/{seed}/{row['sample_id']}".encode()).digest()

    used, selected = set(), []
    for r in sorted(rows, key=priority):
        if r["group_id"] in used:
            continue
        with Image.open(bench / r["image"]) as im:
            if not 10 <= im.width / im.height <= 30 or two_rows(im):
                continue
            if sha256(im.convert("RGB").tobytes()).hexdigest() != r["pixel_sha256"]:
                raise ValueError("Changed replication image")
        selected.append(r)
        used.add(r["group_id"])
        if len(selected) == 2 * n:
            return list(zip(selected[:n], selected[n:], strict=True))
    raise ValueError(f"Only {len(used)} eligible blocks")

"""Score frozen predictions after generation, including caption-only controls."""
from functools import lru_cache
from statistics import mean
import json

from .cec_mini import indexed, MANIFEST, write
from .cec_table_width import OUTPUT
from ..metrics.table_teds import compute_teds


def variants(row):
    base = row["baseline"]
    probe = row.get("probe")
    changed = probe and probe["inferred"] != probe["old_width"]
    return dict(replay=row.get("replay", base), baseline=base, cec=row["cec"], expanded=row["expanded"],
                deferred=row["deferred"], width_only=row["deferred"] if changed else base,
                drop_only=base.split("<nl>", 1)[1] if probe else base, omit=row["omit"])


def report(version):
    path = OUTPUT / f"paddle{version}"
    records = {k: r for k, r in indexed(MANIFEST).items() if r["task"] == "table"}
    rows = indexed(path / "results.jsonl")
    replay = indexed(path / "replay.jsonl")
    if not rows.keys() == records.keys() == replay.keys():
        raise ValueError("Incomplete table evaluation")
    for sid, r in rows.items():
        r["replay"] = replay[sid]["pred"]
    score = lru_cache(None)(compute_teds)
    by_id = []
    for sid, row in rows.items():
        scores = {name: score(records[sid]["gt"], pred) for name, pred in variants(row).items()}
        by_id.append(dict(sample_id=sid, **scores))
        if "probe" in row:
            print(version, sid[:18], scores, flush=True)
    summary = {}
    for name in variants(next(iter(rows.values()))):
        delta = [r[name][0]-r["baseline"][0] for r in by_id]
        summary[name] = dict(teds=mean(r[name][0] for r in by_id),
                             structure=mean(r[name][1] for r in by_id),
                             win=sum(v>1e-6 for v in delta), loss=sum(v < -1e-6 for v in delta),
                             changed=sum(variants(r)[name]!=r["baseline"] for r in rows.values()))
        print(version, name, summary[name], flush=True)
    write(path / "scores.jsonl", by_id)
    (path / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    for v in (18, 16):
        report(v)

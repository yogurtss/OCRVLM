from dataclasses import dataclass
from pathlib import Path
import json

import pandas as pd
from PIL import Image

from ..config import read
from ..metrics.causal import logits, sign


@dataclass
class Context:
    cfg: dict
    adapter: object
    root: Path
    data: Path

    @property
    def limits(self):
        return self.cfg["limits"]

    def samples(self):
        with (self.data / "manifest.jsonl").open(encoding="utf8") as f:
            for line in f:
                yield json.loads(line)

    def prepare(self, row, prefix=None):
        with Image.open(self.data / row["image"]) as im:
            return self.adapter.prepare(
                im.convert("RGB"),
                row["target_bbox"],
                row["prefix_gt"] if prefix is None else prefix,
            )

    def groups(self):
        chosen = read(self.root / "behavior/groups.json")
        groups = {k: {} for k in chosen}
        for row in self.samples():
            if row["group_id"] in groups:
                groups[row["group_id"]][row["visual"] + row["prior"]] = row
        for group in groups.values():
            yield Quartet(self, group)


class Quartet:
    def __init__(self, ctx, rows):
        self.ctx, self.rows = ctx, rows
        self.prepared = {k: ctx.prepare(row) for k, row in rows.items()}
        self.ids = self.candidates("AA")

    def candidates(self, key):
        r = self.rows[key]
        return self.ctx.adapter.candidate_ids(
            self.prepared[key], (r["candidate_a"], r["candidate_b"])
        )

    def meta(self, key):
        r = self.rows[key]
        return {
            k: r[k]
            for k in (
                "sample_id",
                "group_id",
                "template_id",
                "split",
                "visual",
                "prior",
                "seed",
                "evidence_level",
            )
        }

    def forward(self, key, capture=(), edits=None):
        return self.ctx.adapter.forward(self.prepared[key], capture, edits)

    def score(self, key, edits=None):
        return logits(self.forward(key, edits=edits).logits, self.ids)["L"]

    def pairs(self, factors=None):
        for factor in factors or self.ctx.cfg["patch"]["factors"]:
            for k in self.rows:
                v, p = k
                swap = {"A": "B", "B": "A"}
                d = swap[v] + p if factor == "visual" else v + swap[p]
                source, prefix = d, d
                if factor in ("image", "prefix"):
                    mixed = f"{factor}_{k}"
                    source, prefix = (d, k) if factor == "image" else (k, d)
                    if mixed not in self.prepared:
                        self.prepared[mixed] = self.ctx.prepare(
                            self.rows[source], self.rows[prefix]["prefix_gt"]
                        )
                    d = mixed
                toward = swap[v] if factor == "visual" else swap[p]
                yield (
                    k,
                    d,
                    dict(
                        **self.meta(k),
                        factor=factor,
                        donor=self.rows[d]["sample_id"] if d in self.rows else d,
                        donor_image=self.rows[source]["sample_id"],
                        donor_prefix=self.rows[prefix]["sample_id"],
                        direction=toward + "->" + swap[toward],
                        sign=sign(toward),
                        conflict=v != p,
                        alignment="matched_query_grid",
                    ),
                )


def write(rows, path):
    df = pd.DataFrame(rows)
    df.to_parquet(path, index=False)
    return df


def checkpoint_dir(ctx, out, *, selected):
    from hashlib import sha256

    source = Path(__file__).resolve().parents[1]
    version = sha256()
    for path in sorted(source.rglob("*.py")):
        version.update(path.read_bytes())
    if selected:
        version.update((ctx.root / "behavior/groups.json").read_bytes())
    state = read(ctx.root / "run_manifest.json")
    for key in ("config", "data_hash"):
        version.update(json.dumps(state[key], sort_keys=True).encode())
    version.update(json.dumps(ctx.adapter.revision).encode())
    return out / "checkpoints" / version.hexdigest()


def checkpointed_groups(ctx, out, *tables, rng=None):
    """Commit a whole quartet only after all its directions and controls have completed."""
    from ..config import save

    folder = checkpoint_dir(ctx, out, selected=True)
    for q in ctx.groups():
        key = q.rows["AA"]["group_id"]
        file = folder / (key + ".json")
        if file.exists():
            saved = read(file)
            for table, rows in zip(tables, saved["tables"], strict=True):
                table.extend(rows)
            if rng is not None:
                fmt, internal, gauss = saved["rng"]
                rng.setstate((fmt, tuple(internal), gauss))
            continue
        starts = [len(table) for table in tables]
        yield q
        save(
            file,
            dict(
                tables=[table[start:] for table, start in zip(tables, starts)],
                rng=rng.getstate() if rng else None,
            ),
        )

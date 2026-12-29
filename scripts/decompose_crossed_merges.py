"""Does paying for the unmerged Y alone explain reversal between first token and EOS?"""

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from run_hncd_config import load_config

from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read
from ocr_mech.data.paired_glyphs import crossed_views
from ocr_mech.data.render import local_font
from ocr_mech.interventions.prefix_mass import SurfaceIndex, analyze_cross
from ocr_mech.metrics.public_mini import paired_interval


def summary(systems):
    n = len(systems[0])
    for truth in ("both", "a", "b"):

        def effect(r, side=truth):
            a, b = r[2] - r[1], r[5] - r[4]
            return (a + b) / 2 if side == "both" else a if side == "a" else b

        for key, sub in [
            ("native_first", None),
            ("native_joint", None),
            ("native_full", None),
            ("native_joint", "native_first"),
            ("native_full", "native_joint"),
            ("split_first", None),
            ("split_joint", None),
            ("mass_x", None),
            ("mass_xy", None),
            ("mass_x", "native_first"),
            ("mass_xy", "native_joint"),
        ]:
            series = [
                [effect(r[key]) - (effect(r[sub]) if sub else 0.0) for r in model]
                for model in systems
            ]
            left, right = series
            gap = [b - a for a, b in zip(left, right, strict=True)]
            row = dict(truth=truth, measure=key if not sub else key + "_minus_" + sub, n=n)
            for name, data in [("paddle18", left), ("ovis", right), ("ovis_minus_paddle18", gap)]:
                lo, hi = paired_interval(data, list(range(n)))
                row.update(
                    {
                        name: fmean(data),
                        name + "_lo": lo,
                        name + "_hi": hi,
                        name + "_positive": sum(x > 0 for x in data),
                        name + "_negative": sum(x < 0 for x in data),
                    }
                )
            yield row


@torch.inference_mode()
def run(args):
    lock = args.work / "pairs.json"
    meta = read(lock)
    cfg = load_config(args.config)
    font = local_font(dict(language="zh", font_size=36))
    if digest(font.path) != meta["font"] or cfg["runtime"] != meta["runtime"]:
        raise ValueError("Different font or inference settings")
    models = []
    for mi, name in enumerate(("paddle18", "ovis")):
        spec = cfg["models"][name]
        if (
            spec != meta["models"][mi]
            or digest(Path(spec["path"]) / "tokenizer.json") != meta["tokenizers"][mi]
        ):
            raise ValueError("Different model or tokenizer")
        cache = args.work / f"{name}-decomposition.jsonl"
        original = args.work / f"{name}.jsonl"
        tag = [digest(lock), digest(original)]
        old = list(map(json.loads, original.read_text().splitlines()))
        if len(old) != len(meta["pairs"]):
            raise ValueError("Incomplete first experiment")
        data = []
        if cache.exists():
            for i, z in enumerate(map(json.loads, cache.read_text().splitlines())):
                if z["tag"] != tag or i != z["index"]:
                    raise ValueError("Incompatible cache")
                data.append(z["values"])
        if len(data) > len(old) or (args.cached and len(data) != len(old)):
            raise ValueError("Bad diagnostic length")
        if len(data) < len(old):
            ctx = line_context(spec, cfg["runtime"], args.device)
            idx = SurfaceIndex(ctx.tok)
            with cache.open("a", encoding="utf8") as stream:
                for i in range(len(data), len(old)):
                    pair = meta["pairs"][i]
                    values = analyze_cross(ctx, idx, pair, crossed_views(pair, font))
                    print(
                        json.dumps(dict(index=i, tag=tag, values=values), allow_nan=False),
                        file=stream,
                        flush=True,
                    )
                    data.append(values)
                    if len(data) % 25 == 0:
                        print(name, len(data), flush=True)
            del ctx, idx
        diffs = []
        for i, (values, first) in enumerate(zip(data, old, strict=True)):
            if first["index"] != i:
                raise ValueError("Crossed ordering mismatch")
            x = first["values"]
            values["native_full"] = x["native"]["full"]
            for kind in ("native", "split"):
                diffs.extend(
                    abs(a - b)
                    for a, b in zip(values[kind + "_first"], x[kind]["first"], strict=True)
                )
        print(
            name,
            "absolute first log-gap differences, mean/max",
            fmean(diffs),
            max(diffs),
            flush=True,
        )
        models.append(data)
    rows = list(summary(models))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: round(v, 8) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/server.yaml")
    p.add_argument("--work", type=Path, default=Path("runs/crossed_merges"))
    p.add_argument("--cached", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())

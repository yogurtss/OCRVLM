"""On identical two-transcript images, change which text has the right-merged token."""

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
from tokenizers import Tokenizer

from ocr_mech.adapters.context_lines import line_context
from ocr_mech.config import digest, read, save
from ocr_mech.data.paired_glyphs import crossed_pairs, crossed_views
from ocr_mech.data.render import local_font
from ocr_mech.experiments.merge_probe import compare_neighbors
from ocr_mech.metrics.public_mini import paired_interval


def effects(values, truth, encoding, channel):
    # g is A minus B under both models. The two target glyphs are the only
    # pixels which differ between the two ground truths. Both neighbors are Y.
    scores = values[encoding][channel]
    a, b = scores[2] - scores[1], scores[5] - scores[4]
    return {"a": a, "b": b, "both": (a + b) / 2}[truth]


def summarize(records):
    a, b = records
    ids = list(range(len(a)))
    if len(a) != len(b) or not ids:
        raise ValueError("Incomplete crossover")
    for truth in ("both", "a", "b"):
        for encoding in ("native", "split", "native_minus_split"):
            for channel in ("first", "full"):

                def value(row, enc=encoding, stop=channel, glyph=truth):
                    if enc == "native_minus_split":
                        return effects(row, glyph, "native", stop) - effects(
                            row, glyph, "split", stop
                        )
                    return effects(row, glyph, enc, stop)

                left, right = list(map(value, a)), list(map(value, b))
                delta = [y - x for x, y in zip(left, right, strict=True)]
                result = dict(
                    truth=truth,
                    encoding=encoding,
                    stop=channel,
                    n=len(ids),
                    expected_both=sum(x < 0 < y for x, y in zip(left, right, strict=True)),
                )
                for name, series in [
                    ("paddle18", left),
                    ("ovis", right),
                    ("ovis_minus_paddle18", delta),
                ]:
                    lo, hi = paired_interval(series, ids)
                    result.update(
                        {
                            name: fmean(series),
                            name + "_lo": lo,
                            name + "_hi": hi,
                            name + "_positive": sum(v > 0 for v in series),
                            name + "_negative": sum(v < 0 for v in series),
                        }
                    )
                yield result


@torch.inference_mode()
def run(args):
    cfg = load_config(args.config)
    names = ("paddle18", "ovis")
    models = [cfg["models"][n] for n in names]
    files = [Path(m["path"]) / "tokenizer.json" for m in models]
    toks = [Tokenizer.from_file(str(p)) for p in files]
    pairs = list(crossed_pairs(*toks, seed=args.seed))
    font = local_font(dict(language="zh", font_size=36))
    if not pairs:
        raise ValueError("No opposing merges")
    identity = dict(
        seed=args.seed,
        font=digest(font.path),
        models=models,
        tokenizers=[digest(p) for p in files],
        runtime=cfg["runtime"],
        pairs=[list(q) for q in pairs],
    )
    lock = args.work / "pairs.json"
    if lock.is_file() and read(lock) != identity:
        raise ValueError("Different pair list or models, use a new --work directory")
    if not lock.is_file():
        if args.cached or any(args.work.glob("*.jsonl")):
            raise ValueError("Missing pair provenance")
        save(lock, identity)
    out = []
    for name, spec in zip(names, models, strict=True):
        path = args.work / f"{name}.jsonl"
        data = []
        if path.is_file():
            with path.open(encoding="utf8") as f:
                for i, line in enumerate(f):
                    entry = json.loads(line)
                    if i != entry["index"] or not entry["values"]["same_query"]:
                        raise ValueError("Mismatched cached images")
                    data.append(entry["values"])
        if len(data) > len(pairs) or (args.cached and len(pairs) != len(data)):
            raise ValueError("Unexpected cache size")
        if len(data) < len(pairs):
            ctx = line_context(spec, cfg["runtime"], args.device)
            with path.open("a", encoding="utf8") as f:
                for i in range(len(data), len(pairs)):
                    q = pairs[i]
                    scores = compare_neighbors(ctx, q, crossed_views(q, font), horizon=512)
                    if not scores["same_query"]:
                        raise ValueError("The token change altered the common prefix")
                    print(
                        json.dumps(dict(index=i, values=scores), allow_nan=False),
                        file=f,
                        flush=True,
                    )
                    data.append(scores)
                    if len(data) % 25 == 0:
                        print(name, len(data), flush=True)
            del ctx
        out.append(data)
    results = list(summarize(out))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=results[0].keys(), lineterminator="\n")
        w.writeheader()
        for r in results:
            w.writerow({k: round(v, 7) if isinstance(v, float) else v for k, v in r.items()})
    print(len(pairs), "opposing pairs", args.output, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/server.yaml")
    p.add_argument("--seed", type=int, default=20261226)
    p.add_argument("--device", default="cuda")
    p.add_argument("--work", type=Path, default=Path("runs/crossed_merges"))
    p.add_argument("--cached", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())

"""Separate whole-line N-best re-ranking from the oracle value of new candidates."""

import argparse
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from audit_cover_lines import BATCHES, pool
from compare_span_rules import union, write_results
from PIL import Image

from ocr_mech.adapters.context_lines import line_context
from ocr_mech.adapters.ctc import LineCTC
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.experiments.ctc_beam import candidates
from ocr_mech.interventions.cover_fusion import refine
from ocr_mech.interventions.span_fusion import content_mask, fuse, lattice, spans
from ocr_mech.metrics.behavior import distance
from ocr_mech.metrics.public_mini import compact, summarize


def options(b, texts):
    """Relaxed proposal upper bound. Recombination may include unscorable paths."""
    result = {b}
    for s in texts:
        regions = spans(b, s)
        allowed = content_mask(b, s, regions)
        result.update(u for i, u in enumerate(lattice(b, s, regions)) if i & allowed == i)
    return result


def best(scores, b, margin):
    if not scores:
        return b
    total = {s: sum(d.values()) for s, d in scores.items()}
    proposal = max(total, key=total.get)
    return proposal if total[proposal] - total[b] > margin else b


def wins_pool(scores, proposal, margin):
    top = sum(scores[proposal].values())
    return sum(
        math.exp(sum(d.values()) - top) for s, d in scores.items() if s != proposal
    ) < math.exp(-margin)


def reconsider(ctx, ctc, im, original, proposal, greedy, limit, method):
    """Only change the proposed text. Freeze CTC and VLM scoring and the acceptance rule."""
    reading, prob = ctc.read(im)
    if reading != greedy:
        raise ValueError("CTC replay mismatch")
    alternate = SimpleNamespace(alphabet=ctc.alphabet, read=lambda _: (proposal, prob))
    full, _, rec = fuse(ctx, alternate, im, original, limit, **method["spans"])
    chosen, _, _ = refine(ctx, im, original, rec, method["spans"]["margin"], method["cover_budget"])
    return dict(proposal=proposal, full=full, cover=chosen)


def compare(args):
    model = args.model
    ctx = ctc = None
    for batch in [args.suites] if args.suites else BATCHES:
        rows, systems = union(args.matrix, model, batch, ["cover_lines"], minimal=True)
        base, primary = systems["baseline"], systems["cover_lines"]
        raw = {}
        expanded = {}
        for suite in batch:
            folder = args.matrix / suite / model
            cfg = read(folder / "run.json")
            limit = cfg["runtime"]["max_new_tokens"]["text"]
            params = cfg["methods"]["cover_lines"]
            f = folder / "beam8.json"
            stamp = {
                k: digest(folder / k)
                for k in ["baseline.jsonl", "cover_lines.jsonl", "span_fusion.jsonl"]
            }
            stamp.update(
                manifest=cfg["manifest_sha256"],
                implementation=digest(ROOT / "src/ocr_mech/experiments/ctc_beam.py"),
            )
            part = read_rows(folder.parent / "manifest.jsonl")
            if f.exists() and not args.refresh:
                rec = read(f)
                if rec["stamp"] != stamp:
                    raise ValueError(f"Stale cache {f}, use --refresh")
                lines = rec["scores"]
            else:
                if args.cached:
                    raise ValueError(f"Missing {f}")
                if ctx is None:
                    ctx = line_context(cfg["model"], cfg["runtime"], args.device)
                    ctc = LineCTC(params["root"], args.device)
                lines = {}
                for r in part:
                    k = r["sample_id"]
                    greedy = systems["span_fusion"][k].get("line_read")
                    with Image.open(args.bench_root / r["image"]) as image:
                        lines[k] = candidates(
                            ctx, ctc, image.convert("RGB"), base[k]["pred"], greedy, limit
                        )
                save(f, dict(stamp=stamp, scores=lines))
            if set(lines) != {r["sample_id"] for r in part}:
                raise ValueError("Incomplete beam data")
            raw.update(lines)
            extra = folder / "beam8_local.json"
            stamp2 = dict(candidates=digest(f), code=digest(__file__), params=params)
            for module in ["span_fusion", "prefix_mass", "cover_fusion"]:
                stamp2[module] = digest(ROOT / f"src/ocr_mech/interventions/{module}.py")
            if extra.exists() and not args.refresh:
                rec = read(extra)
                if rec["stamp"] != stamp2:
                    raise ValueError(f"Stale cache {extra}, use --refresh")
                local = rec["rows"]
            else:
                if args.cached:
                    raise ValueError(f"Missing {extra}")
                local = {}
                for r in part:
                    k = r["sample_id"]
                    b = base[k]["pred"]
                    greedy = systems["span_fusion"][k].get("line_read")
                    proposal = best(lines[k], b, params["spans"]["margin"])
                    if primary[k]["pred"] != b or proposal in (b, greedy):
                        continue
                    if ctx is None:
                        ctx = line_context(cfg["model"], cfg["runtime"], args.device)
                        ctc = LineCTC(params["root"], args.device)
                    with Image.open(args.bench_root / r["image"]) as image:
                        local[k] = reconsider(
                            ctx, ctc, image.convert("RGB"), base[k], proposal, greedy, limit, params
                        )
                save(extra, dict(stamp=stamp2, rows=local))
            expanded.update(local)
            print(model, suite, len(lines), flush=True)
        margin = params["spans"]["margin"]
        runs = {
            name: {}
            for name in ["two", "beam8", "oracle", "oracle_plus_whole", "oracle_plus_spans"]
        }
        for name in ("plus_whole", "plus_full", "plus_cover", "plus_cover_pool"):
            runs[name] = dict(primary)
        for r in rows:
            k = r["sample_id"]
            b = base[k]["pred"]
            scores = raw[k]
            pair = {
                s: d
                for s, d in scores.items()
                if s in [b, systems["span_fusion"][k].get("line_read")]
            }
            runs["two"][k] = dict(base[k], pred=best(pair, b, margin))
            runs["beam8"][k] = dict(base[k], pred=best(scores, b, margin))
            ask = primary[k]["pred"] == b and runs["beam8"][k]["pred"] not in (
                b,
                systems["span_fusion"][k].get("line_read"),
            )
            if ask != (k in expanded):
                raise ValueError(f"Local review coverage mismatch at {k}")
            if ask:
                fresh = expanded[k]
                if fresh["proposal"] != runs["beam8"][k]["pred"]:
                    raise ValueError(f"Local review proposal mismatch at {k}")
                for name, rule in [("whole", "proposal"), ("full", "full"), ("cover", "cover")]:
                    runs["plus_" + name][k] = dict(base[k], pred=fresh[rule])
                if wins_pool(scores, fresh["proposal"], margin):
                    runs["plus_cover_pool"][k] = dict(base[k], pred=fresh["cover"])
            original = set(pool(b, primary[k]))
            for name, strings in [
                ("oracle", original),
                ("oracle_plus_whole", original | scores.keys()),
                ("oracle_plus_spans", original | options(b, scores)),
            ]:
                ref = compact(r["gt"])
                pred = min(
                    strings, key=lambda x, ref=ref, b=b: (distance(ref, compact(x)), x != b, x)
                )
                runs[name][k] = dict(base[k], pred=pred)
        for name, preds in runs.items():
            z = summarize(rows, base, preds)
            m = z["metrics"]["CER"]
            yield dict(
                model=model,
                suites="+".join(batch),
                method=name,
                n=len(rows),
                before=m["baseline"],
                after=m["method"],
                lo=m["ci95"][0],
                hi=m["ci95"][1],
                changes=z["changes"],
                wins=m["wins"],
                losses=m["losses"],
                original_correct=z["baseline_exact"],
                rescued=z["wrong_to_correct"],
                harmed=z["correct_to_wrong"],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("matrix", type=Path)
    p.add_argument("--model", default="paddle18")
    p.add_argument(
        "--bench-root", type=Path, default=os.getenv("OCR_BENCH_ROOT", "data/benchmarks")
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--suites", nargs="+")
    p.add_argument("--output", type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--cached", action="store_true")
    mode.add_argument("--refresh", action="store_true")
    args = p.parse_args()
    write_results(args.output, list(compare(args)))

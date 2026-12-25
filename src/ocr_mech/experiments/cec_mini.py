"""Replay mini predictions with frozen decision offsets from synthetic dev pairs."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import re
from statistics import mean

import torch
from PIL import Image

from ..data.context_pairs import WORDS
from ..interventions.context import divergence, matched_pair, nested_branches


BENCH = Path("data/benchmarks")
MANIFEST = BENCH / "mini_suite/mini_paddle_lock.jsonl"
ROOT = Path("runs/cec_mini")
KINDS = {"rowspan", "colspan", "nested", "ocr"}
METHODS = ("raw", "global", "cec")


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def indexed(path):
    records = read(path)
    result = {r["sample_id"]: r for r in records}
    if len(result) != len(records):
        raise ValueError(f"Duplicate sample IDs in {path}")
    return result


def calibration(groups, sha):
    pairs = defaultdict(dict)
    for g in groups:
        if g["sha256"] != sha:
            raise ValueError("Mixed model checkpoints")
        for r, v in zip(g["rows"], g["values"], strict=True):
            if r["split"] != "dev" or r["kind"] not in KINDS:
                continue
            h = r["c"]
            key = (r["kind"], h, r["group"])
            if r["family"] not in range(4) or r["x"] in pairs[key]:
                raise ValueError("Unexpected family or duplicate anchor")
            pairs[key][r["x"]] = v["full"][h]
    by_kind = defaultdict(lambda: [[], []])
    for (kind, h, _), pair in pairs.items():
        if set(pair) != {0, 1}:
            raise ValueError("Unpaired calibration images")
        by_kind[kind][h].append(mean(pair.values()))
    return {k: [mean(v) for v in groups] for k, groups in by_kind.items()}


def propose(model, task, pred):
    """Return (event, history, ordered token sequences) without gold annotations."""
    if task == "table":
        ids = model.encode(pred)
        tags = {
            k: model.tok.convert_tokens_to_ids(f"<{k}>")
            for k in ("ecel", "ucel", "lcel", "fcel", "xcel", "nl")
        }
        pair = matched_pair(ids, tags)
        if not pair:
            return None
        j, i, options = pair
        kind = "rowspan" if tags["ucel"] in options else "colspan"
        return kind, options.index(ids[j]), [ids[:i] + [x] + ids[i+1:] for x in options]
    if task == "formula":
        result = nested_branches(pred)
        if result:
            rows, choices = result
            strings = [r["gt"] for r in rows]
            if pred in strings:
                return "nested", strings.index(pred) // 2, list(map(model.encode, choices))
    if task == "text":
        parts = re.split("[，,]", pred)
        for words in WORDS:
            if (len(parts) > 1 and len(set(parts[:-1])) == 1
                    and parts[0] in words and parts[-1] in words):
                stem = pred[:-len(parts[-1])]
                return "ocr", words.index(parts[0]), [model.encode(stem + w) for w in words]
    return None


def margin(model, visual, branches):
    start = divergence(*branches)
    scores = [model.forced(visual, seq, start)[0] for seq in branches]
    return (scores[1] - scores[0]).tolist()


def replay(model, task, pred, path, offsets):
    proposal = propose(model, task, pred)
    if not proposal:
        return {}
    kind, h, branches = proposal
    texts = [model.proc.decode(x, skip_special_tokens=True) for x in branches]
    if pred not in texts:
        return {"skip": "roundtrip"}
    image = Image.open(path).convert("RGB")
    visual = model.visual(model.prepare([image], task))
    m, = margin(model, visual, branches)
    b = offsets[kind]
    return dict(kind=kind, h=h, m=m, offsets=b, choices=texts,
                centers=[0., mean(b), b[h]])


def select(result, pred):
    if "choices" not in result:
        return [pred] * len(METHODS)
    return [result["choices"][int(result["m"] > b)] if result["m"] != b else pred
            for b in result["centers"]]


def write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


@torch.inference_mode()
def run(version):
    from ..adapters.context_paddle import ContextPaddle

    torch.manual_seed(20261225)
    source = Path(f"runs/context_v1/paddle{version}")
    meta = json.loads((source / "routes.json").read_text())
    weights = Path(meta["model"])
    with (weights / "model.safetensors").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != meta["sha256"]:
            raise ValueError("Wrong model for calibration")
    offsets = calibration(read(source / "routes.jsonl"), meta["sha256"])
    out = ROOT / f"paddle{version}"
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(f"runs/oacd_mini_lockbox/paddleocr_vl{version}")
    base = indexed(cache / "baseline.jsonl")
    records = indexed(MANIFEST)
    if records.keys() != base.keys():
        raise ValueError("Incomplete baseline cache")
    info = dict(meta, offsets=offsets, manifest=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
                baseline=hashlib.sha256((cache / "baseline.jsonl").read_bytes()).hexdigest())
    (out / "meta.json").write_text(json.dumps(info, indent=2))
    model = ContextPaddle(weights)
    decisions = []
    preds = defaultdict(list)
    for sid, rec in records.items():
        pred = base[sid]["pred"]
        task = rec["task"]
        result = replay(model, task, pred, BENCH / rec["image"], offsets)
        decisions.append(dict(sample_id=sid, task=task, **result))
        for name, text in zip(METHODS, select(result, pred), strict=True):
            preds[name].append(dict(sample_id=sid, pred=text))
    write(out / "decisions.jsonl", decisions)
    for name, rows in preds.items():
        write(out / f"{name}.jsonl", rows)
    print(version, Counter(r.get("kind", "skip") for r in decisions), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--versions", type=int, nargs="+", default=[18, 16])
    for v in parser.parse_args().versions:
        run(v)

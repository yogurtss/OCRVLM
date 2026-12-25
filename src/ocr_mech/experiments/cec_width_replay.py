"""Validate width repair and hold the number of historical tokens constant."""
import json
from pathlib import Path

from PIL import Image
import torch

from ..adapters.context_paddle import ContextPaddle
from ..metrics.table_teds import compute_teds
from .cec_mini import BENCH, ROOT, indexed, write
from .cec_table_width import OUTPUT, LIMIT, load_tables, initial_rows, span


def repair(model, batch, original, proposed_width, limit=LIMIT):
    title, width, _, _ = initial_rows(original)
    if proposed_width == width:
        return original
    prefix = span(title, proposed_width)
    result = model.continue_from(batch, model.encode(prefix), limit=limit)
    if len(model.encode(result)) >= limit or not result.endswith("<nl>"):
        return original
    return result


def control(model, batch, original):
    title, width, header, _ = initial_rows(original)
    # Compare the original decision against one extra span token vs punctuation.
    original_ids = model.encode(span(title, width) + header)
    longer = model.encode(span(title, width+1) + header)
    slot = original_ids.index(model.tok.convert_tokens_to_ids("<lcel>"))
    dot = model.encode(".")
    placebo = original_ids[:slot] + dot + original_ids[slot:]
    if len(placebo) != len(longer) or len(dot) != 1:
        raise ValueError("Control length mismatch")
    branches = [original_ids, placebo, longer]
    visual = model.visual(batch)
    tags = [model.tok.convert_tokens_to_ids(t) for t in ("<fcel>", "<nl>")]
    margins = []
    for ids in branches:
        inp = model.extend(visual, [ids])
        hidden = model.lm(**inp, use_cache=False).last_hidden_state
        logits = model.head(hidden[0, -1]).float()
        margins.append(float(logits[tags[0]] - logits[tags[1]]))
    return margins


@torch.inference_mode()
def run(version):
    torch.manual_seed(20261225)
    out = OUTPUT / f"paddle{version}"
    records, base = load_tables(version)
    rows = indexed(out / "results.jsonl")
    meta = json.loads((ROOT / f"paddle{version}/meta.json").read_text())
    model = ContextPaddle(Path(meta["model"]))
    results = []
    for sid, rec in records.items():
        pred = base[sid]
        item = dict(sample_id=sid, pred=pred)
        if "probe" in rows[sid]:
            image = Image.open(BENCH / rec["image"]).convert("RGB")
            batch = model.prepare([image], "table")
            item["control"] = control(model, batch, pred)
            width = rows[sid]["probe"]["inferred"]
            item["pred"] = repair(model, batch, pred, width)
            item["teds"] = compute_teds(rec["gt"], item["pred"])
            print(version, sid[:18], item["control"], item["teds"], flush=True)
        results.append(item)
    write(out / "replay.jsonl", results)


if __name__ == "__main__":
    for v in (18, 16):
        run(v)

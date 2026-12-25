"""Test dependence on an early full-width row, under a common 2048-token limit."""
import json
from pathlib import Path
import re

import torch
from PIL import Image

from .cec_mini import BENCH, MANIFEST, ROOT, indexed, write
from .cec_coverage import table_diagnostic

LIMIT = 2048
OUTPUT = Path("runs/cec_table_2048")
CELL = re.compile(r"<[feulx]cel>")


def load_tables(version):
    cache = Path(f"runs/oacd_mini_lockbox/paddleocr_vl{version}")
    base = indexed(cache / "baseline.jsonl")
    extended = indexed(ROOT / f"paddle{version}/budget.jsonl")
    records = {k: r for k, r in indexed(MANIFEST).items() if r["task"] == "table"}
    capped = {k for k in records if base[k]["n_tokens"] == 1024}
    if set(extended) != capped:
        raise ValueError("Incomplete length replay")
    for k, row in extended.items():
        if not row["same_prefix"] or row["n_tokens"] >= LIMIT:
            raise ValueError("Truncated or inconsistent replay")
    return records, {k: extended.get(k, base[k])["pred"] for k in records}


def initial_rows(text):
    rows = text.split("<nl>")
    if len(rows) < 3 or not re.fullmatch(r"<fcel>[^<]+(?:<lcel>)+", rows[0]):
        return None
    header = rows[1]
    first = re.match(r"<fcel>[^<]+", header)
    if not first or header.count("<fcel>") < 2:
        return None
    return rows[0].split("<lcel>")[0], rows[0].count("<lcel>") + 1, header, first[0]


def span(title, width):
    return title + "<lcel>" * (width - 1) + "<nl>"


def boundary_probe(model, batch, title, width, header):
    """Replay each existing header boundary with an identical partial header."""
    visual = model.visual(batch)
    tags = [model.tok.convert_tokens_to_ids(t) for t in ("<fcel>", "<nl>")]
    prefixes = {"omit": "", **{str(k): span(title, k) for k in (width-1, width, width+1)}}
    scores = {}
    for key, prefix in prefixes.items():
        ids = model.encode(prefix + header)
        inp = model.extend(visual, [ids])
        hidden = model.lm(**inp, use_cache=False).last_hidden_state
        end = len(ids)
        start = len(model.encode(prefix))
        indices = [i-1 for i, t in enumerate(ids) if t == tags[0] and i >= start]
        logits = model.head(hidden[0, [i-end for i in indices[1:]] + [-1]]).float()
        scores[key] = (logits[:, tags[0]] - logits[:, tags[1]]).tolist()
    return scores


def deferred(model, batch, fields):
    title, width, header, anchor = fields
    scores = boundary_probe(model, batch, title, width, header)
    # Re-read the body from its first predicted cell on the original image.
    body = model.continue_from(batch, model.encode(anchor), limit=LIMIT)
    inferred = len(CELL.findall(body.split("<nl>")[0]))
    rebuilt = span(title, inferred) + body
    return dict(old_width=width, inferred=inferred, margins=scores, body=body, rebuilt=rebuilt)


@torch.inference_mode()
def run(version):
    from ..adapters.context_paddle import ContextPaddle

    torch.manual_seed(20261225)
    records, base = load_tables(version)
    source = ROOT / f"paddle{version}"
    info = json.loads((source / "meta.json").read_text())
    model = ContextPaddle(Path(info["model"]))
    out = OUTPUT / f"paddle{version}"
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for sid, rec in records.items():
        text = base[sid]
        fields = initial_rows(text)
        item = dict(sample_id=sid, baseline=text, deferred=text, omit=text)
        if fields:
            image = Image.open(BENCH / rec["image"]).convert("RGB")
            batch = model.prepare([image], "table")
            probe = deferred(model, batch, fields)
            if len(model.encode(probe["rebuilt"])) >= LIMIT or not probe["body"].endswith("<nl>"):
                raise ValueError("Continuation failed to complete")
            item.update(probe=probe, deferred=probe["rebuilt"], omit=probe["body"])
            print(version, sid[:18], fields[1], probe["inferred"], probe["body"][:190], flush=True)
        results.append(item)
    write(out / "width.jsonl", results)
    for row in results:
        path = BENCH / records[row["sample_id"]]["image"]
        edits, (raw, cec) = table_diagnostic(model, path, row["baseline"], info["offsets"])
        first = row["baseline"]
        if edits and (edits[0]["m"] > edits[0]["b"]) != edits[0]["orig"] and edits[0]["m"] != edits[0]["b"]:
            ids = model.encode(first)
            event = edits[0]
            tag = "<ecel>" if event["orig"] else ("<ucel>" if event["kind"] == "rowspan" else "<lcel>")
            ids[event["i"]] = model.tok.convert_tokens_to_ids(tag)
            first = model.proc.decode(ids, skip_special_tokens=True)
        row.update(events=edits, raw=raw, cec=first, expanded=cec)
    write(out / "results.jsonl", results)


if __name__ == "__main__":
    for v in (18, 16):
        run(v)

"""Separate mini coverage diagnostics. No use of ground truth during candidate selection."""
import json
from pathlib import Path
from statistics import mean

import torch
from PIL import Image

from .cec_mini import indexed, write, margin, ROOT, MANIFEST, BENCH
from ..data.cec_text import render_pair
from ..interventions.context import matched_pairs


def text_diagnostic(model, path, base, alt):
    if base == alt:
        return {}
    refs = render_pair(base, alt)
    tokens = [model.encode(s) for s in (base, alt)]
    if tokens[0] == tokens[1] or refs[0].tobytes() == refs[1].tobytes():
        return {"skip": "indistinguishable"}
    if all(x == y for x, y in zip(*tokens)):
        for seq in tokens:
            seq.append(model.tok.eos_token_id)
    visual = model.visual(model.prepare([Image.open(path).convert("RGB")], "text"))
    m, = margin(model, visual, tokens)
    ref = margin(model, model.visual(model.prepare(refs, "text")), tokens)
    return {"m": m, "ref": ref, "center": mean(ref)}


def table_diagnostic(model, path, base, offsets):
    ids = model.encode(base)
    tags = {
        k: model.tok.convert_tokens_to_ids(f"<{k}>")
        for k in ("ecel", "ucel", "lcel", "fcel", "xcel", "nl")
    }
    pairs = list(matched_pairs(ids, tags))
    if not pairs or model.proc.decode(ids, skip_special_tokens=True) != base:
        return [], [base, base]
    visual = model.visual(model.prepare([Image.open(path).convert("RGB")], "table"))
    changes = []
    outputs = [ids.copy(), ids.copy()]
    for j, i, options in pairs:
        kind = "rowspan" if tags["ucel"] in options else "colspan"
        h = options.index(ids[j])
        b = offsets[kind][h]
        branches = [ids[:i] + [t] + ids[i+1:] for t in options]
        m, = margin(model, visual, branches)
        for seq, center in zip(outputs, [0., b]):
            if m != center:
                seq[i] = options[int(m > center)]
        changes.append(dict(kind=kind, i=i, j=j, h=h, orig=options.index(ids[i]), m=m, b=b))
    return changes, [model.proc.decode(o, skip_special_tokens=True) for o in outputs]


@torch.inference_mode()
def run(version):
    from ..adapters.context_paddle import ContextPaddle

    torch.manual_seed(20261225)
    out = ROOT / f"paddle{version}"
    info = json.loads((out / "meta.json").read_text())
    model = ContextPaddle(Path(info["model"]))
    cache = Path(f"runs/oacd_mini_lockbox/paddleocr_vl{version}")
    base, alt = [indexed(cache / f"{k}.jsonl") for k in ("baseline", "hncd_v2_lex")]
    records = indexed(MANIFEST)
    if not records.keys() == base.keys() == alt.keys():
        raise ValueError("Missing candidate predictions")
    logs, raw, cec, candidates = [], [], [], []
    for i, (sid, rec) in enumerate(records.items()):
        pred, second = base[sid]["pred"], alt[sid]["pred"]
        path = BENCH / rec["image"]
        task = rec["task"]
        p0 = p1 = p2 = pred
        result = {}
        if task == "text":
            p2 = second
            result = text_diagnostic(model, path, pred, second)
            if "m" in result:
                if result["m"] > 0:
                    p0 = second
                if result["m"] > result["center"]:
                    p1 = second
        if task == "table":
            edits, (p0, p1) = table_diagnostic(model, path, pred, info["offsets"])
            result = dict(events=edits)
        logs.append(dict(sample_id=sid, task=task, **result))
        for rows, p in zip((raw, cec, candidates), (p0, p1, p2)):
            rows.append(dict(sample_id=sid, pred=p))
        if i % 50 == 0:
            print(version, i, flush=True)
    for name, rows in zip(("expanded_log", "expanded_raw", "expanded_cec", "text_alt"),
                          (logs, raw, cec, candidates)):
        write(out / f"{name}.jsonl", rows)


if __name__ == "__main__":
    for v in (18, 16):
        run(v)

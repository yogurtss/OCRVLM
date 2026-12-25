"""Diagnostic only. Repeat truncated greedy baselines with twice the token budget."""
from pathlib import Path
import json

import torch
from PIL import Image

from ..adapters.context_paddle import ContextPaddle
from ..interventions.spatial_contrast import generate_hncd
from ..metrics.table_teds import compute_teds
from .cec_mini import indexed, write, ROOT, MANIFEST, BENCH


@torch.inference_mode()
def run(version):
    torch.manual_seed(20261225)
    out = ROOT / f"paddle{version}"
    meta = json.loads((out / "meta.json").read_text())
    model = ContextPaddle(Path(meta["model"]))
    base = indexed(Path(f"runs/oacd_mini_lockbox/paddleocr_vl{version}/baseline.jsonl"))
    changed = []
    for sid, r in indexed(MANIFEST).items():
        if r["task"] != "table" or base[sid]["n_tokens"] != 1024:
            continue
        image = Image.open(BENCH / r["image"]).convert("RGB")
        ids, _ = generate_hncd(
            model.model, model.prepare([image], "table"), model.eos, None,
            alpha=0., reference_mode="none", max_new_tokens=2048, tokenizer=model.tok,
            merge_size=getattr(model.proc.image_processor, "merge_size", None),
        )
        pred = model.proc.decode(ids, skip_special_tokens=True)
        original = base[sid]["pred"]
        same = model.proc.decode(ids[:1024], skip_special_tokens=True) == original
        before = compute_teds(r["gt"], original)
        after = compute_teds(r["gt"], pred)
        print(version, sid[-28:], same, len(ids), before, after, flush=True)
        changed.append(dict(sample_id=sid, same_prefix=same, n_tokens=len(ids),
                            before=before, after=after, pred=pred))
    write(out / "budget.jsonl", changed)


if __name__ == "__main__":
    for v in (18, 16):
        run(v)

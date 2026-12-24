"""Greedy replay from the prompt with a single prefix-gated attention intervention."""

import pandas as pd

from ..config import save, read
from ..metrics.documents import score_document
from ..interventions.patch import group_edits, same_logits
from .document_trace import mapped, candidates
from .documents import load_image


def replay(root, records, preds, a, cfg):
    opt = cfg["study"]
    layer = opt["layers"][0]
    head = opt["heads"][0]
    site = f"attn.{layer}"
    sites = [site, f"head.{layer}"]
    data = []

    def prepare(row, m):
        img = load_image(root, row)
        prompt = a.prepare(img, (0, 0, *img.size))
        base = mapped(prompt, img.size, row["boxes"][m["start"] : m["stop"]], a.merge)
        return candidates(a, base, row, m)[0]

    for row in records:
        style = row["style"]
        if style not in ("clear", "hand") or row["state"] != "swap":
            continue
        other = next(
            (
                r
                for r in records
                if r["group"] == row["group"]
                and r["state"] == "swap"
                and r["style"] == ("hand" if style == "clear" else "clear")
            ),
            None,
        )
        if not other:
            continue
        key = row["sample_id"]
        path = root / "replay" / f"{key}.json"
        if path.exists():
            data.extend(read(path))
            continue
        m = row["targets"][0]
        p, q = prepare(row, m), prepare(other, m)
        if p.mapping != q.mapping or p.query != q.query or row["gt"] != other["gt"]:
            raise ValueError(f"Cannot replay unmatched pair {key}")
        base = a.forward(p, sites)
        donor = a.forward(q, sites)
        tests = {
            "self": {site: base.cache[site]},
            "attention": {site: donor.cache[site]},
            "head": group_edits(a, [(layer, head)], donor.cache),
        }
        group = []
        for method, edits in tests.items():
            if method == "self":
                same_logits(base.logits, a.forward(p, edits=edits).logits, a.atol)
            raw = a.generate(p, edits)
            if (method == "self" or not p.meta["fired"]) and raw != preds[key]["raw"]:
                raise ValueError(f"Unexpected change without intervention at {key}")
            result = score_document(row, raw)
            group.append(
                dict(
                    sample_id=key,
                    donor=other["sample_id"],
                    method=method,
                    layer=layer,
                    head=head if method == "head" else None,
                    fired=p.meta["fired"],
                    gt=row["gt"],
                    baseline=preds[key]["raw"],
                    raw=raw,
                    exact=result["exact"],
                    outside_cer=result["outside_cer"],
                    status=result["spans"][0]["status"],
                )
            )
        save(path, group)
        data.extend(group)
        print(key, [x["status"] for x in group], flush=True)
    if not data:
        raise ValueError("Replay requires hand and clear images. Use the hand profile.")
    pd.DataFrame(data).to_csv(root / "replay.csv", index=False)

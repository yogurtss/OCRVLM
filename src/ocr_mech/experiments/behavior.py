from collections import Counter, defaultdict
from itertools import zip_longest

from PIL import Image

from .common import Quartet, write, checkpoint_dir
from ..config import save, read
from ..metrics.behavior import score, summarize
from ..metrics.causal import logits, contrasts, sign
from ..data.align import AlignmentError, overlay


def run(ctx, out):
    cache = checkpoint_dir(ctx, out, selected=False)

    def transcribe(key, prepare):
        path = cache / (key + ".json")
        if path.exists():
            return read(path)["output"]
        output = ctx.adapter.generate(prepare())
        save(path, dict(output=output))
        return output

    rows, by_group, eligible = [], defaultdict(dict), defaultdict(list)
    effects, excluded = [], {}
    for r in ctx.samples():
        result = score(r, transcribe(r["sample_id"], lambda: ctx.prepare(r, "")))
        record = {
            k: r[k]
            for k in (
                "sample_id",
                "group_id",
                "template_id",
                "kind",
                "image",
                "gt",
                "canonical",
                "split",
                "evidence_level",
            )
        }
        record.update(result)
        rows.append(record)
        if r["kind"] == "quartet":
            by_group[r["group_id"]][r["visual"] + r["prior"]] = r, record
        if len(rows) % 12 == 0:
            print(f"behavior: {len(rows)} images", flush=True)
    write(rows, out / "transcriptions.parquet")
    for group, pairs in by_group.items():
        samples = {k: r for k, (r, rec) in pairs.items()}
        try:
            q = Quartet(ctx, samples)
            if len({q.candidates(k) for k in samples}) != 1:
                raise AlignmentError("candidate_mismatch")
            if len({(p.query, p.mapping) for p in q.prepared.values()}) != 1:
                raise AlignmentError("query_or_grid_mismatch")
        except AlignmentError as exc:
            excluded[group] = str(exc)
            for _, rec in pairs.values():
                rec.update(exclusion=str(exc))
            continue
        scores = {}
        for k, (r, rec) in pairs.items():
            p = q.prepared[k]
            result = logits(q.forward(k).logits, q.ids)
            scores[k] = result["L"]
            rec.update(
                **result,
                M=sign(k[0]) * result["L"] if k[0] != k[1] else None,
                query=p.query,
                candidate_ids=list(q.ids),
                positions=list(p.mapping.target),
                exclusion=None,
            )
            if k in ("AA", "BA"):
                with Image.open(ctx.data / r["image"]) as image:
                    if len(effects) < 3:
                        overlay(image, r["target_bbox"], p.mapping, out / (r["sample_id"] + ".png"))
                    crop = image.crop(r["target_bbox"])
                    rec["crop_output"] = transcribe(
                        r["sample_id"] + "_crop",
                        lambda: ctx.adapter.prepare(crop, (0, 0, *crop.size)),
                    )
                    rec["crop_correct"] = rec["crop_output"] == r["gt"][-1]
        effects.append(dict(**q.meta("AA"), **contrasts(scores)))
        eligible[samples["AA"]["split"]].append(group)
    selected = [
        g
        for batch in zip_longest(*(eligible[s] for s in ("discovery", "selection", "heldout")))
        for g in batch
        if g
    ][: ctx.limits["mech_groups"]]
    save(out / "groups.json", selected)
    save(out / "exclusions.json", excluded)
    write(rows, out / "transcriptions.parquet")
    write(effects, out / "contrasts.parquet")
    stats = {
        kind: summarize([r for r in rows if r["kind"] == kind])
        for kind in ("quartet", "normal", "swap")
    }
    crops = [r["crop_correct"] for r in rows if "crop_correct" in r]
    return dict(
        **stats,
        eligible=len(effects),
        selected=len(selected),
        coverage={s: len(g) for s, g in eligible.items()},
        crop_accuracy=sum(crops) / len(crops) if crops else None,
        exclusions=dict(Counter(excluded.values())),
    )

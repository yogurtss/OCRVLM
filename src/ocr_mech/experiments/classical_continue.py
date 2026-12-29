"""Isolate the effect of updating the VLM history from editing the word itself."""

import torch

from ..interventions import ink_candidates as candidates
from ..interventions import visual_decode as decoder
from ..interventions import word_branches as branches


@torch.inference_mode()
def compare_histories(ctx, image, draft, obs, limit, replay):
    source = draft["pred"]
    result = decoder.search(ctx, image, draft, obs, limit, "guided", replay=replay)
    changed = result["edits"]
    texts = {
        "guided": result["pred"],
        "sequential": result["pred"],
        "first": source,
        "resume_old": source,
        "resume_new": source,
    }
    counts = {"triggered": int(bool(changed)), "replayed": 0, "accepted": len(changed)}
    if not changed:
        return {"texts": texts, "counts": counts}

    def update(history, edit, tail):
        if source == history + edit["old"] + tail:
            return replay(history, edit, tail)
        counts["replayed"] += 1
        return branches.compare(ctx, image, history, edit, tail, limit)

    alt = decoder.search(ctx, image, draft, obs, limit, "sequential", replay=update)
    texts["sequential"] = alt["pred"]
    counts["sequential_changed"] = int(alt["pred"] != result["pred"])
    first = changed[0]
    texts["first"] = candidates.apply(source, [first])
    left = source[: first["start"]]
    batch = ctx.prepare([image], "text")
    for name, baseline in (("old", source), ("new", texts["first"])):
        prefix = left + first[name]
        ids = branches.enc(ctx, prefix)
        if not ids or len(ids) >= limit:
            raise ValueError("Previously accepted branch no longer representable")
        text = ctx.continue_from(batch, ids, limit)
        if not text.startswith(prefix):
            raise ValueError("Prefix changed during decoding")
        texts["resume_" + name] = text
        counts[name + "_drift"] = int(text != baseline)
    return {"texts": texts, "counts": counts}

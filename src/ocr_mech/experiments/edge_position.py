"""First-token and termination measurements on identical histories and canvases."""

from __future__ import annotations

import torch
from PIL import Image

from ..data.edge_position import NAMES, cross_position
from ..tracing.stop_probe import stop_odds, visual_rows


def _scores(context, view, ids, *, complete):
    if not ids:
        return dict(start=None, end=None, argmax_start=None, argmax_stop=None)
    inputs = context.extend(view, [ids])
    state = context.lm(**inputs, use_cache=False).last_hidden_state
    logits = context.head(state[0, [view[0].size(1) - 1, -1]]).float()
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite logits")
    return dict(
        start=float(stop_odds(logits[0], {ids[0]})),
        end=float(stop_odds(logits[1], context.eos)) if complete else None,
        argmax_start=int(logits[0].argmax()) == ids[0],
        argmax_stop=int(logits[1].argmax()) in context.eos if complete else None,
    )


@torch.inference_mode()
def position_effects(context, root, target, other, limit=160):
    with Image.open(root / target["image"]) as x, Image.open(root / other["image"]) as y:
        batch = context.prepare(cross_position(x, y), "text")
    reads = list(context.greedy(batch, limit=limit))
    if len(reads) != len(NAMES):
        raise ValueError("Incomplete position experiment")
    ids = reads[0]["ids"]
    complete = bool(ids) and not reads[0]["truncated"]
    visual, pos = context.visual(batch)
    grid = visual_rows(
        batch, context.model.config.image_token_id, context.proc.image_processor.merge_size, pos
    )
    results, reference = {}, {}
    human = context.encode(target["gt"])
    if not human or context.tok.decode(human, skip_special_tokens=True) != target["gt"]:
        raise ValueError("Cannot reproduce the reference history")
    for i, (name, row) in enumerate(zip(NAMES, reads, strict=True)):
        view = visual[i : i + 1], pos[:, :1]
        results[name] = dict(
            **row,
            **_scores(context, view, ids, complete=complete),
            onset_matches=row["ids"][:1] == ids[:1] if ids else None,
            prefix_matches=row["ids"][: len(ids)] == ids if complete else None,
        )
        reference[name] = _scores(context, view, human, complete=True)
    return dict(
        target=target["sample_id"],
        donor=other["sample_id"],
        grid=list(grid.shape),
        trials=results,
        annotated=reference,
    )

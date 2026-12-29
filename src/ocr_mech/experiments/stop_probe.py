"""Counterfactual stopping experiment on a fixed clean, freely generated history."""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from ..data.edge_pairs import HEIGHT, LEVELS, LINE, canvases
from ..interventions.scoped_fusion import propose_scope
from ..tracing.stop_probe import intervene


@torch.inference_mode()
def probe_pair(context, bench: Path, target, donor, ctc, limit=160):
    with Image.open(bench / target["image"]) as a, Image.open(bench / donor["image"]) as b:
        views = canvases(a, b)
    batch = context.prepare(views, "text")
    reads = list(context.greedy(batch, limit=limit))
    if len(reads) != len(LEVELS):
        raise ValueError("Missing condition")
    if not reads[0]["ids"] or reads[0]["truncated"]:
        raise ValueError("Clean history missing or incomplete")
    probe = intervene(
        context, batch, reads[0]["ids"], LEVELS.index("three_quarters"), 0.75 * LINE / HEIGHT
    )
    trials = {}
    for i, (name, image, output) in enumerate(zip(LEVELS, views, reads, strict=True)):
        proposed = None
        trace = {}
        if not output["truncated"] and output["pred"]:
            reading = ctc.read(image)[0]
            proposed, trace = propose_scope(
                image, output["pred"], reading, lambda x: ctc.read(x)[0]
            )
        trials[name] = dict(
            output,
            stop_log_odds=probe["odds"][i],
            matches_history=output["ids"][: len(reads[0]["ids"])] == reads[0]["ids"],
            scope=proposed or output["pred"],
            trace=trace,
        )
    probe.pop("odds")
    return dict(target=target["sample_id"], donor=donor["sample_id"], trials=trials, **probe)

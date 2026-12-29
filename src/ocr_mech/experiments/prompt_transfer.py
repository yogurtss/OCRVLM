"""Transfer the mean prompt displacement across paired OCR scenes with disjoint images."""

from statistics import fmean

import torch
from PIL import Image

from ..data.edge_pairs import LEVELS, canvases
from ..interventions.isolated_line import shorter
from ..tracing.prompt_transfer import MODES, add_observation, contrast, prefill, shifted, trajectory

PRIMARY = "three_quarters"
CONDITIONS = ("clean", "half", PRIMARY, "full")


def inputs(ctx, root, pair, names):
    with Image.open(root / pair[0]["image"]) as a, Image.open(root / pair[1]["image"]) as b:
        images = canvases(a, b)
    batch = ctx.prepare([images[LEVELS.index(name)] for name in names], "text")
    layout, values = prefill(ctx, batch)
    return layout, dict(zip(names, values, strict=True))


def truncate(tok, record, before, after):
    """Only remove a suffix of the actual generated text, at a changed stopping decision."""
    ids, original = record["ids"], record["pred"]
    if len(ids) != len(before) or len(ids) != len(after):
        raise ValueError("Unexpected replay length")
    if record["truncated"]:
        return original
    for j, (left, right) in enumerate(zip(before, after, strict=True), 1):
        if left < 0 < right and j < len(ids):
            short = tok.decode(ids[:j], skip_special_tokens=True).rstrip()
            if shorter(original, short) and original.startswith(short):
                return short
    return original


def check_pair(pair, item):
    if tuple(r["sample_id"] for r in pair) != (item["target"], item["donor"]):
        raise ValueError("Wrong history for paired scene")


@torch.inference_mode()
def estimate(ctx, root, pairs, development):
    """No paper labels in the displacement or constant-bias control."""
    total, layout, diffs = {}, None, []
    for i, pair in enumerate(pairs):
        current, views = inputs(ctx, root, pair, ("clean", PRIMARY))
        if layout is not None and layout != current:
            raise ValueError("Training grid or template changed")
        layout = current
        diff, error = contrast(views["clean"][1], views[PRIMARY][1], layout)
        add_observation(total, diff)
        diffs.append(error)
        if (i + 1) % 12 == 0:
            print("directions", i + 1, flush=True)
    for tensor in total.values():
        tensor.div_(len(pairs))
    gains = []
    for pair, item in zip(pairs, development, strict=True):
        check_pair(pair, item)
        ids = item["trials"]["clean"]["ids"]
        current, views = inputs(ctx, root, pair, (PRIMARY,))
        if layout != current:
            raise ValueError("Mismatched dev grid")
        prompt, cache = views[PRIMARY]
        scores = [
            trajectory(ctx, prompt, shifted(cache, layout, total, mode), ids)[-1]
            for mode in ("none", "positive")
        ]
        gains.append(scores[1] - scores[0])
    return dict(
        delta=total, layout=layout, bias=fmean(gains), prefix_error=max(diffs), n=len(pairs)
    )


@torch.inference_mode()
def test_pair(ctx, root, pair, item, fit):
    check_pair(pair, item)
    layout, views = inputs(ctx, root, pair, CONDITIONS)
    if layout != fit["layout"]:
        raise ValueError("This direction is valid only on the original grid and template")
    trials, basis = item["trials"], fit["delta"]
    ids = trials["clean"]["ids"]
    if not ids or trials["clean"]["truncated"]:
        raise ValueError("No valid clean trajectory")
    summary = {}
    for name, (prompt, cache) in views.items():
        modes = ["none", "positive", "identity"]
        paired, error = contrast(views["clean"][1], cache, layout)
        if name == PRIMARY:
            modes.extend(k for k in MODES if k != "positive")
            modes.append("paired")

        def score(history, mode):
            patched = (
                shifted(cache, layout, paired, "positive")
                if mode == "paired"
                else shifted(cache, layout, basis, mode)
            )
            return trajectory(ctx, prompt, patched, history)

        replay = {mode: score(ids, mode) for mode in modes}
        identity = max(
            abs(a - b) for a, b in zip(replay["identity"], replay["none"], strict=True)
        )
        if identity > 0.04:
            raise ValueError(f"Self-patch changed EOS odds by {identity}")
        trial = trials[name]
        repaired = {"positive": trial["pred"], "bias": trial["pred"]}
        if trial["ids"] and not trial["truncated"]:
            native, proposed = [
                replay[mode] if trial["ids"] == ids else score(trial["ids"], mode)
                for mode in ("none", "positive")
            ]
            for method, values in (
                ("positive", proposed),
                ("bias", [v + fit["bias"] for v in native]),
            ):
                repaired[method] = truncate(ctx.tok, trial, native, values)
        summary[name] = dict(
            end={m: s[-1] for m, s in replay.items()},
            internal_peak={m: max(s[:-1]) for m, s in replay.items()} if len(ids) > 1 else {},
            drift=replay["none"][-1] - trial["stop_log_odds"],
            prefix_error=error,
            identity=identity,
            predictions=dict(baseline=trial["pred"], **repaired),
        )
    return dict(target=item["target"], donor=item["donor"], trials=summary)

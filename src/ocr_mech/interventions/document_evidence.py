"""Challenge a frozen greedy transcription on a second grid and check it on a third."""

from __future__ import annotations

import math
import re

import torch

from .view_replay import Reading, resample, well_formed_table


def _display(text):
    text = text.strip()
    for left, right in ((r"\[", r"\]"), ("$$", "$$"), (r"\(", r"\)"), ("$", "$")):
        if text.startswith(left):
            return left if text.endswith(right) and len(text) > len(left) + len(right) else None
    return ""


def _paired(text, pairs):
    stack = []
    for item in text:
        if item in pairs:
            stack.append(pairs[item])
        elif not stack or stack.pop() != item:
            return False
    return not stack


def valid_proposal(task, base, text):
    """Basic format safeguards. These do not establish mathematical correctness."""
    if not text.strip() or "�" in text or not base or text == base:
        return False
    if not 0.5 <= len(text) / len(base) <= 2:
        return False
    if task == "text":
        return True
    if task == "table":
        if "<table" not in base.lower():
            return well_formed_table(text)
        if not re.fullmatch(r"\s*<table\b[^>]*>.*?</table>\s*", text, re.I | re.S):
            return False
        tags = re.findall(r"<(/?(?:table|tr|td|th))\b[^>]*>", text.lower())
        return (
            tags.count("table") == 1
            and "tr" in tags
            and bool({"td", "th"} & set(tags))
            and _paired(tags, {tag: "/" + tag for tag in ("table", "tr", "td", "th")})
        )
    if task != "formula" or _display(text) is None or _display(text) != _display(base):
        return False
    body = re.sub(r"\\.", "", text)
    if not _paired(re.findall(r"[{}]", body), {"{": "}"}):
        return False
    env = re.findall(r"\\(begin|end)\{([^}]+)\}", text)
    return _paired(env, {("begin", name): ("end", name) for _, name in env})


def choose_grid(gains, margin):
    """Compare both complete, native strings against EOS on every sampling grid."""
    if len(gains) != 3 or not all(map(math.isfinite, gains)):
        raise ValueError("Expected three finite grid preferences")
    a, b, c = gains
    return b > 0 and c > 0 and a + b + c > margin


def _resolution(adapter, cap):
    size = adapter.kwargs.get("processor_kwargs", {}).get("images_kwargs", {}).get("size")
    size = size or adapter.processor.image_processor.size
    shortest = int(size["shortest_edge"])
    longest = min(cap, int(size["longest_edge"]))
    if longest < shortest or shortest <= 0:
        raise ValueError("Invalid processor area limits")
    return shortest, longest


def _path(tok, read):
    """No retokenization if the decoder recorded its original emitted IDs."""
    text = read["pred"]
    ids = read.get("token_ids")
    if ids is None:
        ids = tok.encode(text, add_special_tokens=False)
    if not ids or tok.decode(ids, skip_special_tokens=True) != text:
        return None
    return list(ids) + [tok.eos_token_id]


@torch.inference_mode()
def check_grid(adapter, decode, image, task, cached, limit, *, scale, verify, margin, cap, area):
    base = cached["pred"]
    log = dict(route="unchanged", triggers=0, grid_attempt=False)

    def reject(reason):
        return base, cached["n_tokens"], dict(log, reason=reason)

    if not base or cached["at_limit"] or cached["n_tokens"] > cap:
        return reject("length")
    low, high = _resolution(adapter, area)
    row = dict(task=task, sample_id="sampling")
    alt_img = resample(image, scale, True, low, high)
    alt_batch = adapter.prepare(alt_img, row)
    budget = min(limit, cap + 1)
    alt, n, trace = decode(alt_batch, task, budget, "baseline")
    log.update(grid_attempt=True, alternate_tokens=n)
    if not alt or "�" in alt or n >= budget:
        return reject("incomplete")
    if alt == base:
        return reject("agreement")
    log["alternate"] = alt
    if not valid_proposal(task, base, alt):
        return reject("format")
    other = dict(trace, pred=alt)
    paths = [_path(adapter.tok, sample) for sample in (cached, other)]
    if any(ids is None or len(ids) > budget for ids in paths):
        return reject("encoding")
    log["native_ids"] = "token_ids" in cached and "token_ids" in other
    check = resample(image, verify, False, low, high)
    grids, preferences = [], []
    for batch in (adapter.prepare(image, row), alt_batch, adapter.prepare(check, row)):
        view = Reading(adapter, batch)
        grids.append(list(view.grid))
        before, after = (math.fsum(view.score(ids)) for ids in paths)
        preferences.append(after - before)
        del view
    log["grids"] = grids
    if not all(map(math.isfinite, preferences)):
        return reject("nonfinite")
    log["preferences"] = preferences
    if not choose_grid(preferences, margin):
        return reject("disagreement")
    return alt, n, dict(log, triggers=1, route="grid")


@torch.inference_mode()
def check_region(adapter, decode, context, ctc, image, task, cached, limit, *, primary, grid):
    """Keep primary edits separate from grid checks. Preserve every original refusal."""
    from .selective import selective_read
    from .table_caption import upper_rule_support

    if task == "text" or adapter.arch == "paddle":
        options = {k: v for k, v in primary.items() if k not in ("root", "engine")}
        pred, n, info = selective_read(adapter, context, ctc, image, task, cached, limit, **options)
        if info.get("route") == "caption":
            support = upper_rule_support(image, info["boundary"])
            if support > 0.5:
                return (
                    cached["pred"],
                    cached["n_tokens"],
                    dict(
                        route="unchanged", triggers=0, reason="header", upper_rule_support=support
                    ),
                )
            info["upper_rule_support"] = support
        if pred != cached["pred"] or info.get("reason") in {"ambiguous_band", "multiple_bands"}:
            return pred, n, info
    return check_grid(adapter, decode, image, task, cached, limit, **grid)

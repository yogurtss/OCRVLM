"""Vary only the first separator decision in a single native greedy decoding."""

from contextlib import contextmanager

import torch

from ..interventions.spatial_contrast import generate_hncd


def symbols(ctx):
    result = []
    for text in ("|", " |", "｜", "·"):
        tokens = ctx.encode(text)
        if len(tokens) != 1 or ctx.tok.decode(tokens) != text:
            raise ValueError("Need single-token, reversible separator IDs")
        result.append(tokens[0])
    if len(set(result)) != len(result) or set(result) & ctx.eos:
        raise ValueError("Expected four distinct printable symbols")
    return result


class Separator:
    def __init__(self, ids, mode):
        if mode not in ("replay", "bar", "dot", "once", "always"):
            raise ValueError("Unknown separator intervention")
        self.ids = ids
        self.mode = mode
        self.edited = []
        self.steps = 0

    def __call__(self, module, args, scores):
        if scores.ndim != 3 or tuple(scores.shape[:2]) != (1, 1):
            raise ValueError("Expected one next token from one greedy request")
        step = self.steps
        self.steps += 1
        if self.mode == "replay":
            return
        if self.mode in ("bar", "dot"):
            if step:
                return
            target = self.ids[0 if self.mode == "bar" else -1]
            changed = torch.full_like(scores, -torch.inf)
            changed[0, 0, target] = 0
            self.edited.append(step)
            return changed
        if self.mode == "once" and self.edited:
            return
        banned = self.ids[:3]
        if int(scores[0, 0].argmax()) not in banned:
            return
        self.edited.append(step)
        changed = scores.clone()
        changed[0, 0, banned] = -torch.inf
        return changed


@contextmanager
def intervene(head, edit):
    hook = head.register_forward_hook(edit)
    try:
        yield
    finally:
        hook.remove()


@torch.inference_mode()
def observe(ctx, image, masked, *, limit):
    """Replay both native views. Exclude the assigned symbol from all suffix readouts."""
    ids = symbols(ctx)

    def request(batch, mode):
        op = Separator(ids, mode)
        with intervene(ctx.head, op):
            path, _ = generate_hncd(
                ctx.model, batch, ctx.eos, None, tokenizer=ctx.tok,
                max_new_tokens=limit, alpha=0, reference_mode="none",
            )
        if op.steps < len(path) or not op.steps:
            raise ValueError("Decoder did not visit the hooked output head")
        forced = mode in ("bar", "dot")
        if forced and path[:1] != [ids[0 if mode == "bar" else -1]]:
            raise ValueError("Assigned first symbol was not emitted")
        suffix = path[1:] if forced else path
        return dict(
            pred=ctx.proc.decode(suffix, skip_special_tokens=True),
            ids=path, capped=len(path) == limit, edited=op.edited,
        )

    result = {}
    for view, rgb in (("original", image), ("masked", masked)):
        batch = ctx.prepare([rgb], "text")
        for mode in ("replay", "bar", "dot"):
            result[view + "_" + mode] = request(batch, mode)
    trial = result["masked_replay"]
    first = next((i for i, t in enumerate(trial["ids"]) if t in ids[:3]), None)
    for mode in ("once", "always"):
        new = request(batch, mode) if first is not None else trial
        if first is not None and (
            new["ids"][:first] != trial["ids"][:first] or new["edited"][:1] != [first]
            or (mode == "once" and len(new["edited"]) != 1)
        ):
            raise ValueError("A change preceded the intended first separator")
        if mode == "always" and set(new["ids"]) & set(ids[:3]):
            raise ValueError("An excluded separator was still emitted")
        result[mode] = new
    return dict(symbols=ids, reads=result)

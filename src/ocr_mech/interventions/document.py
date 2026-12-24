"""Query-local interventions. Keep grouped K/V edits confined to one output head."""

from contextlib import contextmanager
from itertools import combinations
import random

import torch
import torch.nn.functional as F

from .patch import group_edits, heads


def modified_head(a, p, layer, h, base, donor, part):
    spec = a.head_spec(layer)
    name = f"head.{layer}"
    span = spec.span(h)
    kv = spec.kv(h)
    shared = slice(kv * spec.dim, (kv + 1) * spec.dim)
    # Q and K are patched pre-RoPE. The native forward retains recipient positions.
    if part == "map":
        weights = donor[f"weights.{layer}"][h].float()
        values = base[f"value.{layer}:all"][:, shared].float()
        own = base[f"weights.{layer}"][h].float()
        diff = (weights - own) @ values
        result = base[name].clone()
        result[0, span] += diff.to(result)
    elif part == "output":
        result = donor[name]
    else:
        changes = {}
        for key in {"q": ["query"], "k": ["key"], "v": ["value"], "kv": ["key", "value"]}[part]:
            site = f"{key}.{layer}"
            replacement = base[site].clone()
            sl = span if key == "query" else shared
            replacement[:, sl] = donor[site][:, sl]
            changes[site] = replacement
        # GQA siblings also saw the K/V change in this temporary forward.
        # Discard everything except the selected head, then replay from scratch.
        result = a.forward(p, [name], changes).cache[name]
    return {name: heads(spec, [h], result)}


@contextmanager
def block_direct(a, p, layers, indices):
    """Recompute the last query's attention output after removing selected key positions."""
    handles = []

    def register(layer):
        attn = a.sites[f"attn.{layer}"].module
        spec = a.head_spec(layer)
        cache = {}

        def value(mod, args, out):
            cache["v"] = out

        def remove(mod, args, out):
            hidden, weights, *rest = out
            w = weights[0, :, p.query, :].float().clone()
            w[:, list(indices)] = 0
            total = w.sum(1, keepdim=True)
            if (total <= 0).any():
                raise ValueError("Cannot renormalize empty attention support")
            w = w / total
            v = cache.pop("v")[0].reshape(-1, spec.kv_count, spec.dim)
            v = v.transpose(0, 1).repeat_interleave(spec.count // spec.kv_count, dim=0)
            mixed = torch.bmm(w.to(v).unsqueeze(1), v).reshape(1, -1)
            changed = hidden.clone()
            changed[0, p.query] = F.linear(mixed, mod.o_proj.weight, mod.o_proj.bias)[0]
            recorded = weights.clone()
            recorded[0, :, p.query] = w.to(weights)
            return (changed, recorded, *rest)

        handles.append(attn.v_proj.register_forward_hook(value))
        handles.append(attn.register_forward_hook(remove))

    try:
        for layer in layers:
            register(layer)
        yield
    finally:
        for hook in handles:
            hook.remove()


def ablations(a, opt, seed):
    layer = opt["layers"][0]
    selected = opt["heads"]
    rng = random.Random(seed)
    for size in range(1, len(selected) + 1):
        for combo in combinations(selected, size):
            group = [(layer, h) for h in combo]
            label = "+".join(map(str, combo))
            yield f"zero_{label}", group_edits(a, group)
            choices = sorted(set(range(a.head_spec(layer).count)) - set(selected))
            for k in range(opt["random_controls"]):
                control = rng.sample(choices, size)
                yield f"random_{label}_{k}_{control}", group_edits(a, [(layer, h) for h in control])
    late = tuple(opt["compensation"])
    for label, group in (
        ("late", [late]),
        ("first_late", [(layer, selected[0]), late]),
        ("all_late", [(layer, h) for h in selected] + [late]),
    ):
        yield label, group_edits(a, group)

    def scale(alpha):
        def edit(x):
            x[:, a.head_spec(layer).span(selected[0])] *= alpha
            return x

        return edit

    for alpha in opt["scales"]:
        yield f"scale_{alpha}", {f"head.{layer}": scale(alpha)}

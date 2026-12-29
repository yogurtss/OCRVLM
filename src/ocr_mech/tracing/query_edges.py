"""Matched, query-local attention edge interventions for offline full-sequence probes."""

from contextlib import contextmanager

import torch


def masked_query(module, hidden, attention, query, edits):
    """The condition axis repeats for each compared path. All other edges are unchanged."""
    batch, n, _ = hidden.shape
    heads = module.num_heads
    if not edits or batch % len(edits) or not 0 <= query < n:
        raise ValueError("Invalid condition count or query")
    if attention is None:
        # SDPA may infer the causal mask internally. Make it explicit for the replay.
        attention = hidden.new_full((1, 1, n, n), torch.finfo(hidden.dtype).min).triu_(1)
    if attention.shape[-2:] != (n, n):
        raise ValueError("Expected full unpadded teacher forcing without a KV cache")
    blocked = False if attention.dtype == torch.bool else torch.finfo(attention.dtype).min
    mask = attention.expand(batch, heads, n, n).clone()
    for row, edit in enumerate(edits):
        if edit is None:
            continue
        indices, keys = edit
        if not indices or min(indices) < 0 or max(indices) >= heads:
            raise ValueError("Head out of range")
        if not len(keys):
            continue
        if min(keys) < 0 or max(keys) > query or len(set(keys)) >= query + 1:
            raise ValueError("Invalid or empty attention support")
        h = torch.tensor(indices, device=hidden.device)
        k = torch.tensor(keys, device=hidden.device)
        mask[row :: len(edits), h[:, None], query, k[None, :]] = blocked
    return mask


@contextmanager
def block_edges(layers, query, layout):
    def install(module, edits):
        def pre_hook(mod, args, kwargs):
            hidden = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            mask = masked_query(mod, hidden, kwargs.get("attention_mask"), query, edits)
            return args, dict(kwargs, attention_mask=mask)

        return module.register_forward_pre_hook(pre_hook, with_kwargs=True)

    hooks = []
    try:
        for layer, edits in layout.items():
            hooks.append(install(layers[layer].self_attn, edits))
        yield
    finally:
        for hook in hooks:
            hook.remove()

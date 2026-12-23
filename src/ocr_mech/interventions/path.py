from .patch import group_edits, same_logits
from ..metrics.causal import logits


def mediation(q, k, base, donor, layer, head, sham=False):
    a = q.ctx.adapter
    receiver = f"mlp.{layer}"
    sender = group_edits(a, [(layer, head)], donor.cache)
    sent = q.forward(k, [receiver], sender)
    original = logits(base.logits, q.ids)["L"]
    changed = logits(sent.logits, q.ids)["L"]
    mediated = q.forward(k, edits={receiver: sent.cache[receiver]})
    clamped = q.forward(k, edits={**sender, receiver: base.cache[receiver]})
    if sham:
        for check in (sent, mediated, clamped):
            same_logits(check.logits, base.logits, a.atol)
    lr = logits(mediated.logits, q.ids)["L"]
    blocked = logits(clamped.logits, q.ids)["L"]
    return dict(
        L0=original,
        Ls=changed,
        Lr=lr,
        Ls_clamp=blocked,
        ME=lr - original,
        BE=changed - blocked,
        TE=changed - original,
    )


def edge_edits(adapter, selected, base, donor, prepared):
    edits = {}
    for i, h in selected:
        receiver = f"mlp.{i}"
        if receiver in edits:
            raise ValueError("Direct joint edges require distinct receivers")
        edits[receiver] = adapter.receiver_edge_patch(i, h, base, donor, prepared)
    return edits

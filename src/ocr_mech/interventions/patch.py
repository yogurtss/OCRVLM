import torch


def heads(spec, indices, source=None):
    def edit(current):
        if current.shape[-1] != spec.dim * spec.count:
            raise ValueError("Head layout mismatch")
        if source is not None and source.shape != current.shape:
            raise ValueError("Head source shape mismatch")
        result = current.clone()
        for head in indices:
            span = spec.span(head)
            result[..., span] = 0 if source is None else source[..., span].to(current)
        return result

    return edit


def fixed_value(spec, head, weights, positions, donor, recipient):
    kv = spec.kv(head)
    if donor.shape != recipient.shape or donor.shape != (len(positions), spec.kv_count * spec.dim):
        raise ValueError("Value shape mismatch")
    values = (donor.float() - recipient.float()).reshape(len(positions), spec.kv_count, spec.dim)
    delta = weights[head, list(positions)].float() @ values[:, kv, :]

    def edit(current):
        result = current.clone()
        result[0, spec.span(head)] += delta.to(current)
        return result

    return edit


def group_edits(adapter, selected, donor=None):
    layers = {}
    for layer, head in selected:
        layers.setdefault(layer, []).append(head)
    return {
        f"head.{i}": heads(adapter.head_spec(i), ids, None if donor is None else donor[f"head.{i}"])
        for i, ids in layers.items()
    }


def same_logits(x, y, tolerance):
    torch.testing.assert_close(x, y, atol=tolerance, rtol=0)

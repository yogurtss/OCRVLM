from contextlib import contextmanager

import torch


def positions(name, prepared, length):
    mapping = prepared.mapping
    if name.startswith("vision"):
        target = mapping.raw
    elif name.startswith("projector"):
        target = mapping.merged
    elif name.endswith(":all"):
        return list(range(length))
    elif name.endswith(":visual"):
        target = mapping.target
    elif name.endswith(":far"):
        outside = [i for i in mapping.image_ids if i not in mapping.target]
        return sorted(outside, key=lambda i: -min(abs(i - j) for j in mapping.target))[
            : len(mapping.target)
        ]
    elif name.startswith(("value", "key")):
        return list(mapping.target)
    else:
        return [prepared.query]
    if name.endswith(":other"):
        other = [i for i in range(length) if i not in target]
        if len(other) < len(target):
            raise ValueError("Insufficient control tokens")
        return sorted(other, key=lambda i: -min(abs(i - j) for j in target))[: len(target)]
    return list(target)


def transform(name, site, output, prepared, edits, captured, capture):
    packed = isinstance(output, tuple)
    x = output[site.slot] if packed else output
    if not isinstance(x, torch.Tensor):
        raise NotImplementedError(f"Tensor unavailable at {name}. Check eager attention.")
    if name.startswith("weights"):
        if x.ndim != 4 or x.shape[0] != 1:
            raise ValueError("Expected [1,heads,query,key]")
        captured[name] = x[0, :, prepared.query, :].detach().cpu().clone()
        return output
    if x.ndim not in (2, 3) or (x.ndim == 3 and x.shape[0] != 1):
        raise ValueError(f"Unexpected layout at {name}: {x.shape}")
    idx = positions(name, prepared, x.shape[-2])
    selected = x.reshape(-1, x.shape[-1])[idx]
    if name in edits:
        edit = edits[name]
        update = edit(selected.clone()) if callable(edit) else edit
        if update.shape != selected.shape:
            raise ValueError(f"Patch shape mismatch at {name}: {update.shape} vs {selected.shape}")
        selected = update.to(x)
        x = x.clone()
        x[..., idx, :] = selected if x.ndim == 2 else selected.unsqueeze(0)
    if name in capture:
        captured[name] = selected.detach().cpu().clone()
    if packed:
        return output[: site.slot] + (x,) + output[site.slot + 1 :]
    return x


@contextmanager
def trace(sites, prepared, capture=(), edits=None):
    edits = edits or {}
    handles, captured = [], {}
    visited = set()

    def register(name):
        site = sites[name.split(":")[0]]

        def apply(output):
            visited.add(name)
            return transform(name, site, output, prepared, edits, captured, capture)

        if site.pre:
            return site.module.register_forward_pre_hook(lambda module, args: apply(args))
        return site.module.register_forward_hook(lambda module, args, out: apply(out))

    try:
        requested = set(capture) | set(edits)
        for name in sorted(requested):
            handles.append(register(name))
        yield captured
        if visited != requested:
            raise RuntimeError(f"Hooks not reached: {requested - visited}")
    finally:
        for handle in handles:
            handle.remove()

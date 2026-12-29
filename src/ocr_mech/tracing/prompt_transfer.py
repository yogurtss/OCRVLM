"""Prefill interventions at fixed post-image prompt sites, before any answer tokens."""

from copy import deepcopy

import torch

from .stop_probe import stop_odds, visual_rows
from .stop_routes import recurrent

MODES = ("positive", "reverse", "roll", "keys", "values", "prompt", "memory")


def prefill(context, batch):
    """Generate one cache at a time with identical prompts, grids, and positions."""
    visual, pos = context.visual(batch)
    grid = visual_rows(
        batch, context.model.config.image_token_id, context.proc.image_processor.merge_size, pos
    )
    begin, stop = int(grid.min()), int(grid.max()) + 1
    if stop - begin != grid.numel() or stop == visual.size(1):
        raise ValueError("Expected one contiguous grid followed by non-image tokens")
    outputs = []
    for i in range(len(visual)):
        emb = visual[i : i + 1]
        cache = context.lm(
            inputs_embeds=emb,
            position_ids=pos[:, :1],
            attention_mask=batch["attention_mask"][i : i + 1],
            use_cache=True,
        ).past_key_values
        outputs.append(((emb, pos[:, :1]), cache))
    layout = dict(
        begin=begin,
        stop=stop,
        grid=list(grid.shape),
        tokens=batch["input_ids"][0].tolist(),
        positions=pos[:, 0].tolist(),
    )
    return layout, outputs


def sites(cache, start):
    """Yield writable views. Recurrent states have no directly editable token index."""
    for i, layer in enumerate(cache.layers):
        if recurrent(layer):
            for name in ("conv_states", "recurrent_states"):
                states = getattr(layer, name)
                for j, state in states.items():
                    if not torch.is_tensor(state):
                        raise ValueError("Uninitialized recurrent state")
                    yield f"memory.{i}.{name}.{j}", state
        else:
            for name in ("keys", "values"):
                tensor = getattr(layer, name)
                if tensor.ndim != 4 or tensor.size(0) != 1 or not 0 < start < tensor.size(-2):
                    raise ValueError("Expected a single unpadded prompt cache")
                yield f"{name}.{i}", tensor[..., start:, :]


def contrast(clean, exposed, layout):
    """Compute a direction and check earlier prompt slots for visual leakage."""
    before, after = (dict(sites(c, layout["stop"])) for c in (clean, exposed))
    if not before or before.keys() != after.keys():
        raise ValueError("Incompatible cache layers")
    prefix = []
    for a, b in zip(clean.layers, exposed.layers, strict=True):
        if not recurrent(a) and layout["begin"]:
            for name in ("keys", "values"):
                x, y = (getattr(layer, name)[..., : layout["begin"], :] for layer in (a, b))
                prefix.append((x.float() - y.float()).abs().max())
    discrepancy = float(torch.stack(prefix).max()) if prefix else 0.0
    result = {}
    for key, x in before.items():
        if x.shape != after[key].shape:
            raise ValueError("Changed state dimensions")
        result[key] = x.float() - after[key].float()
    return result, discrepancy


def add_observation(total, observation):
    if not total:
        total.update({k: v.clone() for k, v in observation.items()})
        return
    if total.keys() != observation.keys():
        raise ValueError("Incompatible cache layout")
    for k, tensor in total.items():
        if tensor.shape != observation[k].shape:
            raise ValueError("Incompatible slot counts")
        tensor.add_(observation[k])


def shifted(cache, layout, delta, mode):
    """Use fresh copies even on the identity arm. The decoder updates states in place."""
    if mode not in (*MODES, "none", "identity"):
        raise ValueError(mode)
    target = deepcopy(cache)
    if mode == "none":
        return target
    writable = dict(sites(target, layout["stop"]))
    if writable.keys() != delta.keys():
        raise ValueError("Different layer assignments")
    for k, data in writable.items():
        group = k.split(".")[0]
        if mode in {"keys", "values", "memory"} and group != mode:
            continue
        if mode == "prompt" and group == "memory":
            continue
        step = delta[k]
        if step.shape != data.shape:
            raise ValueError("Changed patch shape")
        if mode == "roll":
            step = torch.roll(step, step.shape[-1] // 2, -1)
        alpha = {"identity": 0.0, "reverse": -1.0}.get(mode, 1.0)
        data.copy_(torch.add(data.float(), step, alpha=alpha))
    return target


def trajectory(context, prompt, cache, history, *, last_only=False):
    """Queries after each fixed answer token. No activation affects the first output token."""
    if not history:
        raise ValueError("No query after an empty answer")
    inputs = context.extend(prompt, [history])
    hidden = context.lm(
        inputs_embeds=inputs["inputs_embeds"][:, -len(history) :],
        attention_mask=inputs["attention_mask"],
        position_ids=inputs["position_ids"][..., -len(history) :],
        past_key_values=cache,
        use_cache=True,
    ).last_hidden_state[0]
    if len(hidden) != len(history):
        raise ValueError("Incomplete fixed prefix")
    if last_only:
        hidden = hidden[-1:]
    chunks = []
    for part in hidden.split(32):
        logits = context.head(part).float()
        chunks.append(stop_odds(logits, context.eos))
    scores = torch.cat(chunks)
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite stopping evidence")
    return scores.tolist()

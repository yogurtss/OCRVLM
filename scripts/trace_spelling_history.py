"""Per-word teacher forcing and matched history cache exchanges on one fixed OCR image."""

from copy import deepcopy
import re

import torch
import torch.nn.functional as F

from ocr_mech.tracing import stop_routes as routes
from ocr_mech.tracing.future_context import query


def logits(ctx, visual, prefix):
    inputs = query(ctx, visual, prefix)
    states = ctx.lm(**inputs, use_cache=False).last_hidden_state
    return ctx.head(states[0, -1]).float()


def margins(ctx, visual, plan):
    """One common-query logit difference and two paths, both ending at the word."""
    shared, after = plan["common"], plan["suffix"]
    scores = logits(ctx, visual, shared)
    tails, drift = {}, 0.0
    for key, ids in after.items():
        tail = scores.log_softmax(-1)[ids[0]]
        if len(ids) > 1:
            inputs = query(ctx, visual, shared + ids[:-1])
            states = ctx.lm(**inputs, use_cache=False).last_hidden_state
            step = ctx.head(states[0, -len(ids):]).float()
            errors = [(step[0, path[0]] - scores[path[0]]).abs() for path in after.values()]
            drift = max(drift, float(max(errors)))
            following = torch.tensor(ids[1:], device=scores.device)
            tail += step[1:].log_softmax(-1).gather(1, following[:, None]).sum()
        tails[key] = tail
    difference = scores[after["X"][0]] - scores[after["O"][0]]
    return dict(first=float(difference), word=float(tails["X"]-tails["O"]), causal_drift=drift)


def groups(prompt, a, b, device):
    """Use 1 for genuinely different earlier IDs, 2 for later common rows and 4 for pre-change."""
    if not a or a == b or len(a) != len(b) or a[-1] != b[-1] or prompt < 1:
        raise ValueError("Require equal positions and query with different earlier tokens")
    different = [i for i, (j, k) in enumerate(zip(a, b, strict=True)) if j != k]
    out = torch.full((prompt + len(a) - 1,), 4, dtype=torch.long, device=device)
    out[prompt+different[0]:] = 2
    out[[prompt+i for i in different]] = 1
    return out


def endpoints(ctx, visual, a, b):
    sites = groups(visual[0].size(1), a, b, visual[0].device)
    first, second = (query(ctx, visual, ids) for ids in (a, b))
    if (not torch.equal(first["position_ids"], second["position_ids"]) or
            not torch.equal(first["attention_mask"], second["attention_mask"]) or
            not torch.equal(first["inputs_embeds"][:, -1], second["inputs_embeds"][:, -1])):
        raise ValueError("Position, padding, or final query changed")
    x = routes.prefix_cache(ctx, first)
    t = routes.prefix_cache(ctx, second)
    limit = 16 if any(map(routes.recurrent, x.layers)) else 8
    return first, x, t, sites, limit


def influence(ctx, visual, target, third):
    """Decision cache only. Never swap the decision query or the answer token."""
    if target["suffix"] != third["suffix"]:
        raise ValueError("Different comparison tokens")
    args, x, t, sites, limit = endpoints(ctx, visual, target["common"], third["common"])
    base, ref = (routes.last_logits(ctx, args, deepcopy(c)) for c in (x, t))
    choices = [target["suffix"][k][0] for k in ("X", "O")]
    margins, error = [], 0
    for bits in range(limit):
        swapped = routes.exchange(x, t, sites, bits)
        out = routes.last_logits(ctx, args, swapped)
        if bits in (0, limit-1):
            expected = ref if not bits else base
            error = max(error, float((out-expected).abs().max()))
        if not torch.isfinite(out).all():
            raise ValueError("Invalid query")
        margins.append(float(out[choices[0]]-out[choices[1]]))
    if error > 0.04:
        raise ValueError("Full or self exchange failed")
    return dict(odds=margins, error=error, slots=[int((sites == n).sum()) for n in (1, 2, 4)])


def first_word(text, closed=False):
    """Do not count a substring, a later word or an unfinished token sequence."""
    pattern = r"\s*([A-Za-z]+)(?=[^A-Za-z]" + (r"|$" if closed else "") + ")"
    match = re.match(pattern, text)
    return match[1] if match else None


def continue_word(ctx, prefix, inputs, cache, n=16):
    """Generate after the preceding text, including no part of the probed second spelling."""
    mask = inputs["attention_mask"]
    last = inputs["inputs_embeds"][:, -1:]
    pos = inputs["position_ids"][..., -1:]
    answer = []
    observed = None
    for _ in range(n):
        state = ctx.lm(inputs_embeds=last, attention_mask=mask, position_ids=pos,
                       past_key_values=cache, use_cache=True)
        cache = state.past_key_values
        token = int(ctx.head(state.last_hidden_state[0, -1]).argmax())
        eos = token in ctx.eos
        if not eos:
            answer.append(token)
        decoded = ctx.tok.decode(prefix["free"] + answer, skip_special_tokens=True)
        if not decoded.startswith(prefix["left"]):
            raise ValueError("Generated output altered its prefix")
        tail = decoded[len(prefix["left"]):]
        observed = first_word(tail, eos)
        if eos or observed or re.match(r"\s*[^A-Za-z\s]", tail):
            break
        mask = F.pad(mask, (0, 1), value=1)
        last = ctx.lm.embed_tokens(mask.new_tensor([[token]]))
        pos = pos + 1
    return dict(word=observed, tokens=answer)


def greedy(ctx, visual, record):
    data = query(ctx, visual, record["free"])
    return continue_word(ctx, record, data, routes.prefix_cache(ctx, data))


def exchanged_words(ctx, visual, target, third):
    """Keep the previous query fixed. Compare the two directions of the same exchange."""
    data, x, t, sites, limit = endpoints(ctx, visual, target["free"], third["free"])

    def read(bits):
        record = third if bits in (0, 1) else target
        return continue_word(ctx, record, data, routes.exchange(x, t, sites, bits))

    src = continue_word(ctx, target, data, deepcopy(x))
    dst = continue_word(ctx, third, data, deepcopy(t))
    if read(0) != dst or read(limit-1) != src:
        raise ValueError("Greedy identity or full exchange failed")
    return {"X": src, "T": dst, "to_X": read(1), "to_T": read(limit-2)}


@torch.inference_mode()
def evaluate(ctx, image, plan):
    batch = ctx.prepare([image], "text")
    visual = ctx.visual(batch)
    later = plan["later"]
    direct = {k: margins(ctx, visual, condition) for k, condition in later.items()}
    result = dict(early=margins(ctx, visual, plan["first"]), later=direct,
                  grid=batch["image_grid_thw"][0].tolist())
    reading = {"O": greedy(ctx, visual, later["O"])}
    if "T" in later:
        result["matched"] = {k: margins(ctx, visual, z) for k, z in plan["matched"].items()}
        measured = influence(ctx, visual, later["X"], later["T"])
        drift = max(abs(direct[k]["first"]-measured["odds"][i]) for k, i in (("T", 0), ("X", -1)))
        result["exchange"] = dict(measured, split_drift=drift)
        reading.update(exchanged_words(ctx, visual, later["X"], later["T"]))
    else:
        reading["X"] = greedy(ctx, visual, later["X"])
    return dict(**result, greedy=reading)

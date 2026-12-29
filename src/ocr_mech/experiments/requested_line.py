"""Cross text order, a single instruction token, and pixel availability on the same two lines."""

from __future__ import annotations

import torch
from PIL import Image

from ..data.edge_pairs import WIDTH, LINE, line_strip
from ..tracing.stop_probe import stop_odds

PROMPTS = {
    "en": tuple(
        f"OCR: Read only the {word} line. Return the text exactly as written."
        for word in ("top", "bottom")
    ),
    "zh": tuple(f"OCR: 请只识别第{word}行，按照原文输出。" for word in ("1", "2")),
}
ORDERS = ("ab", "ba")
ROLES = ("top", "bottom")
GAP = 8


def scenes(a, b):
    items = []
    for top, bottom in ((a, b), (b, a)):
        keep_top = Image.new("RGB", (WIDTH, 2 * LINE + 3 * GAP), "white")
        keep_bottom = keep_top.copy()
        keep_top.paste(top, (0, GAP))
        keep_bottom.paste(bottom, (0, 2 * GAP + LINE))
        both = keep_top.copy()
        both.paste(bottom, (0, 2 * GAP + LINE))
        items.append((both, keep_top, keep_bottom))
    return items


def instruction_site(batch, image_id):
    """First two and last two inputs must be matched pairs of requests."""
    ids = batch["input_ids"]
    if len(ids) != 4 or not batch["attention_mask"].all():
        raise ValueError("Expected four unpadded examples")
    diff = (ids[0] != ids[1]).nonzero().flatten()
    if diff.numel() != 1 or not torch.equal(ids[:2], ids[2:]):
        raise ValueError("The two requests must differ at exactly one token")
    i = int(diff.item())
    places = (ids[0] == image_id).nonzero().flatten()
    if not len(places) or i <= int(places.max()) or i >= ids.shape[1] - 1:
        raise ValueError("Instruction token must follow the visual tokens and precede the query")
    return i


def paired_batch(adapter, cases):
    messages = [
        [dict(role="user", content=[dict(type="image", image=im), dict(type="text", text=q)])]
        for im, q in cases
    ]
    inputs = adapter.processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        **adapter.kwargs,
    ).to(adapter.device)
    if not inputs["attention_mask"].all():
        raise ValueError("Unexpected padding in a matched-prompt batch")
    return inputs


@torch.inference_mode()
def run_pair(adapter, context, root, a, b, limit=160):
    with Image.open(root / a["image"]) as x, Image.open(root / b["image"]) as y:
        pairs = scenes(line_strip(x), line_strip(y))
    trials = {}
    default = adapter.prompts.get("text", "OCR:")
    both = paired_batch(adapter, [(full, default) for full, _, _ in pairs])
    isolated = paired_batch(adapter, [(v, default) for _, *pair in pairs for v in pair])
    normal = list(context.greedy(both, limit))
    masked = list(context.greedy(isolated, limit))
    for i, order in enumerate(ORDERS):
        trials[order] = dict(native=dict(full=[normal[i]] * 2, isolated=masked[2 * i : 2 * i + 2]))
    logits, differences = {}, {}
    for lang, prompts in PROMPTS.items():
        complete = [(full, q) for full, _, _ in pairs for q in prompts]
        partial = [(im, q) for _, *parts in pairs for im, q in zip(parts, prompts, strict=True)]
        full, kept = paired_batch(adapter, complete), paired_batch(adapter, partial)
        if not torch.equal(full["input_ids"], kept["input_ids"]):
            raise ValueError("Masking altered the chat template")
        token_id = adapter.model.config.image_token_id
        differences[lang] = instruction_site(full, token_id)
        x, pos = context.visual(full)
        pixels = full["input_ids"][0] == token_id
        if not torch.equal(pos, pos[:, :1].expand_as(pos)):
            raise ValueError("Positions changed")
        if not torch.equal(x[::2, pixels], x[1::2, pixels]):
            raise ValueError("Visual embeddings differ for identical pixels")
        h = context.lm(
            inputs_embeds=x,
            position_ids=pos,
            attention_mask=full["attention_mask"],
            use_cache=False,
        ).last_hidden_state
        logits[lang] = context.head(h[:, -1]).float()
        for key, batch in (("full", full), ("isolated", kept)):
            outputs = list(context.greedy(batch, limit))
            if len(outputs) != 4:
                raise ValueError("Missing request")
            for i, order in enumerate(ORDERS):
                trials[order].setdefault(lang, {})[key] = outputs[2 * i : 2 * i + 2]
    # Neither request nor any generated output depends on a human label.
    ids = {}
    for key, row in zip("ab", (a, b), strict=True):
        tokens = context.encode(row["gt"])
        if not tokens or context.tok.decode(tokens, skip_special_tokens=True) != row["gt"]:
            raise ValueError("Cannot reproduce target tokens")
        ids[key] = tokens[0]
    for lang, scores in logits.items():
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite onset logits")
        for i, order in enumerate(ORDERS):
            sample = trials[order][lang]
            sample["odds"] = [
                stop_odds(scores[2 * i : 2 * i + 2], {ids[k]}).tolist() for k in order
            ]
            sample["start_matches"] = [
                int(scores[2 * i + j].argmax()) == ids[k] for j, k in enumerate(order)
            ]
    return dict(
        a=a["sample_id"],
        b=b["sample_id"],
        trials=trials,
        differences=differences,
        equal_start=ids["a"] == ids["b"],
    )

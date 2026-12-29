"""Two supported interfaces: Paddle text spotting and Ovis region OCR."""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from PIL import Image

from ..config import digest

REGION_SHA = "0b7d7f40b2dffc744e7e93007bea8f8bc5039da65b92c37465a11159a7c88dfc"
REGIONS = {"top": (0, 500), "bottom": (500, 1000), "center": (200, 800)}
_LOCATION = re.compile(r"<\|LOC_(\d{1,4})\|>")
_QUAD = re.compile(r"(?:<\|LOC_\d{1,4}\|>){8}")


def parse_spots(text):
    """Each text segment precedes four (x, y) pairs. Reject incomplete outputs."""
    boxes, pos = [], 0
    for match in _QUAD.finditer(text):
        phrase = text[pos : match.start()].strip()
        values = [int(v) for v in _LOCATION.findall(match[0])]
        if not phrase or "<|" in phrase or max(values) > 1000:
            return []
        y = values[1::2]
        boxes.append(dict(text=phrase, y=sum(y) / 4, height=max(y) - min(y)))
        pos = match.end()
    return [] if text[pos:].strip() else boxes


def assemble(boxes, region, *, nearest=False):
    """Keep the model's reading order even if the predicted line is split."""
    lo, hi = REGIONS[region]
    if not boxes:
        return ""
    if nearest:
        mid = (lo + hi) / 2
        anchor = min(boxes, key=lambda b: abs(b["y"] - mid))
        return "".join(
            b["text"] for b in boxes if abs(b["y"] - anchor["y"]) <= anchor["height"] / 2
        )
    return "".join(b["text"] for b in boxes if lo <= b["y"] < hi)


def region_prompt(template, region):
    lo, hi = REGIONS[region]
    box = json.dumps([0, lo, 999, min(999, hi)], separators=(",", ":"))
    if template.count("{target_region}") != 1:
        raise ValueError("Region OCR template is missing its placeholder")
    return template.strip().replace("{target_region}", box)


def template_for(spec):
    if spec["arch"] == "paddle":
        return "Spotting:"
    if spec["arch"] != "ovis":
        raise ValueError("No supported region interface")
    file = Path(spec["path"]) / "prompts/region_ocr.txt"
    if digest(file) != REGION_SHA:
        raise ValueError("Expected the original OvisOCR3 region prompt")
    return file.read_text(encoding="utf8").strip()


def paddle_resize(image):
    if max(image.size) >= 1500:
        return image
    return image.resize((image.width * 2, image.height * 2), Image.Resampling.LANCZOS)


def prepare(adapter, images, prompt):
    kwargs = {}
    if adapter.arch == "paddle":
        images = [paddle_resize(image) for image in images]
        size = dict(adapter.processor.image_processor.size, longest_edge=2048 * 28 * 28)
        kwargs["processor_kwargs"] = {"images_kwargs": {"size": size}}
    messages = [
        [dict(role="user", content=[dict(type="image", image=im), dict(type="text", text=prompt)])]
        for im in images
    ]
    features = adapter.processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        **kwargs,
    ).to(adapter.device)
    image_id = adapter.model.config.image_token_id
    for ids, shape in zip(features["input_ids"], features["image_grid_thw"], strict=True):
        n = int((ids == image_id).sum())
        if n != int(shape.prod()) // adapter.merge**2:
            raise ValueError("Inconsistent region prompt geometry")
    if not features["attention_mask"].all():
        raise ValueError("Group only unpadded region prompts")
    return features


@torch.inference_mode()
def recognize(adapter, context, images, template, regions, limit):
    """Return each region separately and record failures before any fallback."""
    result = [{} for _ in images]
    paddle = adapter.arch == "paddle"
    calls = [template] if paddle else [region_prompt(template, r) for r in regions]
    for j, query in enumerate(calls):
        tokens = prepare(adapter, images, query)
        for i, record in enumerate(context.greedy(tokens, limit)):
            data = dict(truncated=record["truncated"], tokens=len(record["ids"]))
            if paddle:
                raw = adapter.processor.decode(record["ids"], skip_special_tokens=False)
                boxes = parse_spots(raw)
                data.update(boxes=boxes, raw=raw)
            for r in regions if paddle else [regions[j]]:
                pred = assemble(boxes, r) if paddle else record["pred"]
                nearest = assemble(boxes, r, nearest=True) if paddle else pred
                reason = "truncated" if data["truncated"] else "missing" if not pred else ""
                if "�" in pred:
                    reason = "invalid"
                result[i][r] = dict(
                    data,
                    pred="" if reason else pred,
                    nearest="" if data["truncated"] or "�" in nearest else nearest,
                    failure=reason,
                )
    if any(set(row) != set(regions) for row in result):
        raise ValueError("Incomplete region requests")
    return result

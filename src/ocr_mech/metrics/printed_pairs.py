"""Paired controlled text. All non-target pixels, including other words, are held fixed."""

from __future__ import annotations

from collections import Counter
import math
import re

import numpy as np
from PIL import Image, ImageDraw

from .behavior import distance
from .paired_blocks import exchange


SCALE = 6
RENDER = {"gray14": (14, False), "rgb14": (14, True), "gray28": (28, False)}
FORMS = ("normal", "altered")
REFERENCE = "times.ttf"
TASKS = ("raw", "shape", "templates", "word_fit")
LETTERS = re.compile(r"[a-zA-Z]+")


def validate(record):
    base, variant = [record[k] for k in FORMS]
    lines = record["lines"]
    if (len(lines) != 3 or not all(s.isascii() and s.isprintable() for s in lines)
            or sum(s.count("{}") for s in lines) != 1
            or not any(" {} " in s for s in lines)):
        raise ValueError("Expected one interior target word in a three-line paragraph")
    if (not all(re.fullmatch("[a-z]{4,}", w) for w in (base, variant))
            or len(base) != len(variant) or sum(a != b for a, b in zip(base, variant, strict=True)) != 1):
        raise ValueError("Expected one lowercase substitution")
    tokens = LETTERS.findall(" ".join(lines).format(base))
    if tokens.count(base) != 1 or variant in tokens:
        raise ValueError("Target repeated in context")
    pos = tokens.index(base)
    return tokens[pos-1], tokens[pos+1]


def raster(mask, color):
    """Each grayscale pixel is the rounded mean of the three subpixel samples."""
    if mask.width % SCALE or mask.height % SCALE:
        raise ValueError("Invalid supersampling dimensions")
    w, h = mask.width//SCALE, mask.height//SCALE
    sub = mask.resize((w*3, h), Image.Resampling.LANCZOS)
    rgb = np.asarray(sub).reshape(h, w, 3)
    if not color:
        rgb = np.repeat(np.rint(rgb.mean(2)).astype(np.uint8)[:, :, None], 3, axis=2)
    return Image.fromarray(rgb)


def render(record, font, condition):
    validate(record)
    size, color = RENDER[condition]
    if font.size != size*SCALE:
        raise ValueError("Mismatched font size")
    em = size*SCALE
    o, x = [record[k] for k in FORMS]
    span = max(font.getlength(o), font.getlength(x))
    width = math.ceil((max(font.getlength(line.format(t))
                           for line in record["lines"] for t in (o, x))+2*em)/SCALE)
    height = 6*size
    page = Image.new("L", (width*SCALE, height*SCALE), 255)
    draw = ImageDraw.Draw(page)
    for i, text in enumerate(record["lines"]):
        baseline = int((1.75+1.5*i)*em)
        if "{}" in text:
            a, b = text.split("{}")
            draw.text((em, baseline), a, anchor="ls", fill=0, font=font)
            left = em+font.getlength(a)
            draw.text((left+span, baseline), b, anchor="ls", fill=0, font=font)
            y = baseline
            # Include the antialias filter's support while excluding other text lines.
            box = (math.floor(left/SCALE)-3, math.floor((y-em)/SCALE),
                   math.ceil((left+span)/SCALE)+3, math.ceil((y+.4*em)/SCALE))
        else:
            draw.text((em, baseline), text, anchor="ls", fill=0, font=font)
    images = {}
    for form in FORMS:
        word = record[form]
        alt = page.copy()
        start = left+(span-font.getlength(word))/2
        ImageDraw.Draw(alt).text((start, y), word, anchor="ls", fill=0, font=font)
        images[form] = raster(alt, color)
    a, b = [np.asarray(images[k]) for k in FORMS]
    changed = (a != b).any(2)
    x0, y0, x1, y1 = box
    count = int(changed.sum())
    if not count or changed[y0:y1, x0:x1].sum() != count or min(x0, y0, width-x1, height-y1) < 0:
        raise ValueError("Unexpected changes outside the word box or missing substitution")
    return images, box, count


def target(text, anchors):
    words = LETTERS.findall(text)
    hits = [b for a, b, c in zip(words, words[1:], words[2:]) if (a, c) == anchors]
    return hits[0] if len(hits) == 1 else None


def normalize(text):
    return " ".join(text.split())


def indicators(record, texts):
    anchors = validate(record)
    if set(texts) != set(FORMS) or any(not isinstance(v, str) for v in texts.values()):
        raise ValueError("Expected both transcriptions")
    good, bad = [target(texts[k], anchors) for k in FORMS]
    o, x = [record[k] for k in FORMS]
    errors, sizes = [], []
    for k in FORMS:
        gt = " ".join(record["lines"]).format(record[k])
        errors.append(distance(gt, normalize(texts[k])))
        sizes.append(len(gt))
    tracked = good == o and bad == x
    fixed_o, fixed_x = good == bad == o, good == bad == x
    reverse = good == x and bad == o
    values = dict(pairs=1, track=tracked, normal=good == o, altered=bad == x, both_normal=fixed_o,
                  both_altered=fixed_x, reverse=reverse, other=not (tracked or fixed_o or fixed_x or reverse),
                  no_anchor=good is None or bad is None, perfect=sum(errors) == 0,
                  chars=sum(sizes), edits=sum(errors), edits_normal=errors[0], edits_altered=errors[1],
                  identical=normalize(texts["normal"]) == normalize(texts["altered"]))
    return Counter({k: int(v) for k, v in values.items()})


def group_effect(results, endpoint, reference="raw"):
    """A passage, including all its fonts and rasterizations, is one exchange unit."""
    effects = Counter()
    for page, row in results:
        effects[page] += row["word_fit"][endpoint]-row[reference][endpoint]
    if not effects:
        raise ValueError("No pairs")
    d = list(effects.values())
    return dict(metric=endpoint, groups=len(d), wins=sum(v > 0 for v in d), losses=sum(v < 0 for v in d),
                net=sum(d), exact=exchange(d))


def summarize(samples, results, model):
    if len(samples) != len(results) or {s["id"] for s in samples} != results.keys():
        raise ValueError("Unexpected set of paired results")
    panels, counts, tests = {}, [], []
    for s in samples:
        values = results[s["id"]]
        if set(values) != set(FORMS) or any(set(d) != set(TASKS) for d in values.values()):
            raise ValueError("Missing paired endpoint")
        panels[s["id"]] = {
            k: indicators(s["record"], {f: v[k] for f, v in values.items()}) for k in TASKS
        }
    faces = sorted({s["face"] for s in samples})
    for font in ["all", "other", *faces]:
        for size in ["all", *RENDER]:
            pairs = [(s["page"], panels[s["id"]]) for s in samples
                     if (font == "all" or s["face"] == font or (font == "other" and s["face"] != REFERENCE))
                     and size in ("all", s["render"])]
            if not pairs:
                raise ValueError("Incomplete font or rendering panel")
            meta = dict(model=model, font=font, render=size)
            for k in TASKS:
                t = Counter()
                for _, data in pairs:
                    t.update(data[k])
                counts.append(dict(**meta, stage=k, **t, cer=t["edits"]/t["chars"]))
            if font in ("all", "other") and size == "all":
                for metric in ("track", "normal"):
                    tests.append(dict(**meta, **group_effect(pairs, metric)))
    return counts, tests

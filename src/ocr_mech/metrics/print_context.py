"""Vary visible text around an unchanged central line and measure paired spelling fidelity."""

from collections import Counter, defaultdict
import math

import numpy as np
from PIL import Image, ImageDraw

from . import printed_pairs as paired
from .behavior import distance
from .paired_blocks import exchange


SIZES = (11, 16)
CONDITIONS = ("tight", "blank", "above", "below", "both")
STAGES = ("raw", "word_fit", "advance", "registered", "residual")
# The two contrasts involving "above" and "below" use the same surrounding text.
LAYOUT_TESTS = (("tight", "blank"), ("blank", "above"), ("blank", "below"),
                ("above", "below"), ("blank", "both"))


def check(record):
    context = record["context"]
    if len(context) != 4 or len(set(context)) != 4:
        raise ValueError("Expected four different lines")
    info = dict(record, lines=[" ".join(context[:2]), record["line"], " ".join(context[2:])])
    anchors = paired.validate(info)
    if " {} " not in record["line"]:
        raise ValueError("Expected one central target")
    for k in paired.FORMS:
        text = " ".join(info["lines"]).format(record[k])
        if paired.target(text, anchors) != record[k]:
            raise ValueError("Ambiguous neighboring words")
    return anchors


def lines(record, mode):
    central = [record["line"]]
    extra = record["context"]
    return {"tight": central, "blank": central, "above": extra[:2]+central,
            "below": central+extra[:2], "both": extra[:2]+central+extra[2:]}[mode]


def render(record, font, size):
    """Reuse the rendered central strip and a two-line panel without moving any ink in them."""
    check(record)
    scale = paired.SCALE
    if size not in SIZES or font.size != size*scale:
        raise ValueError("Unexpected font size")
    prefix, suffix = record["line"].split("{}")
    advance = max(font.getlength(record[k]) for k in paired.FORMS)
    left = size*scale+font.getlength(prefix)
    end = left+advance+font.getlength(suffix)
    width = math.ceil(max([end]+[size*scale+font.getlength(s) for s in record["context"]])/scale)+size
    pitch = math.ceil(1.4*size)

    def strip(segments):
        im = Image.new("L", (width*scale, pitch*scale), 255)
        draw = ImageDraw.Draw(im)
        for start, text in segments:
            draw.text((start, size*scale), text, fill=0, anchor="ls", font=font)
        arr = np.asarray(paired.raster(im, True))
        if np.any(arr[[0, -1]] < 235):
            raise ValueError("Vertical clipping")
        return arr

    panel = np.vstack([strip([(size*scale, s)]) for s in record["context"]])
    blank = np.full_like(panel[:2*pitch], 255)
    pages = {}
    for form in paired.FORMS:
        word = record[form]
        center = strip([(size*scale, prefix), (left+(advance-font.getlength(word))/2, word),
                        (left+advance, suffix)])
        part = panel[:2*pitch]
        views = dict(tight=center, blank=np.vstack([blank, center, blank]),
                     above=np.vstack([part, center, blank]), below=np.vstack([blank, center, part]),
                     both=np.vstack([part, center, panel[2*pitch:]]))
        for key, image in views.items():
            pages[key, form] = Image.fromarray(image)
    span = (math.floor(left/scale)-3, math.ceil((left+advance)/scale)+3)
    return pages, pitch, span


def verify(images, pitch, span):
    """Check all intended pixel equalities before exposing a sample to any model."""
    if images.keys() != {(k, v) for k in CONDITIONS for v in paired.FORMS} or pitch <= 0:
        raise ValueError("Incomplete frame set")
    a, b = span
    width = images["tight", "normal"].width
    if not 0 <= a < b <= width:
        raise ValueError("Invalid central word interval")
    for form in paired.FORMS:
        tight, blank, up, down, both = (np.asarray(images[k, form]) for k in CONDITIONS)
        if tight.shape != (pitch, width, 3) or any(
                x.shape != (pitch*5, width, 3) for x in (blank, up, down, both)):
            raise ValueError("Changed canvas size")
        if any(not np.array_equal(x[2*pitch:3*pitch], tight) for x in (blank, up, down, both)):
            raise ValueError("The central scan lines changed")
        if not (np.all(blank[:2*pitch] == 255) and np.all(blank[3*pitch:] == 255)
                and np.all(up[3*pitch:] == 255) and np.all(down[:2*pitch] == 255)
                and np.array_equal(up[:2*pitch], down[3*pitch:])
                and np.array_equal(up[:2*pitch], both[:2*pitch])):
            raise ValueError("Inconsistent preceding or following lines")
    changed = []
    for mode in CONDITIONS:
        x, y = (np.asarray(images[mode, form]) for form in paired.FORMS)
        top = 0 if mode == "tight" else 2*pitch
        mask = np.any(x != y, axis=-1)
        if not mask.any() or mask.sum() != mask[top:top+pitch, a:b].sum():
            raise ValueError("Changed pixels outside the target")
        changed.append(int(mask.sum()))
    if len(set(changed)) != 1:
        raise ValueError("Different substitutions across layouts")
    return changed[0]


def indicators(record, mode, outputs):
    anchors = check(record)
    if set(outputs) != set(paired.FORMS):
        raise ValueError("Missing partner")
    normal, altered = paired.FORMS
    words = {k: paired.target(v, anchors) for k, v in outputs.items()}
    truth = {k: " ".join(lines(record, mode)).format(record[k]) for k in paired.FORMS}
    observed = {k: paired.normalize(outputs[k]) for k in paired.FORMS}
    d = {k: distance(truth[k], observed[k]) for k in paired.FORMS}
    track = all(words[k] == record[k] for k in paired.FORMS)
    # Keeping the target line may be useful even when an unrelated sentence was misread.
    body = all(record["line"].format(record[k]) in observed[k] for k in paired.FORMS)
    return dict(pairs=1, track=track, normal=words[normal] == record[normal],
                altered=words[altered] == record[altered],
                both_normal=all(v == record[normal] for v in words.values()),
                both_altered=all(v == record[altered] for v in words.values()),
                missing=any(v is None for v in words.values()), central=body, perfect=sum(d.values()) == 0,
                identical=observed[normal] == observed[altered],
                chars=sum(len(v) for v in truth.values()), edits=sum(d.values()),
                edits_normal=d[normal], edits_altered=d[altered])


def effect(values, label):
    gains = list(values)
    if len(gains) != 24:
        raise ValueError("Expected the same 24 independently constructed sentences")
    return dict(test=label, n=len(gains), wins=sum(g > 0 for g in gains),
                losses=sum(g < 0 for g in gains), net=sum(gains), exact=exchange(gains))


def measures(scores):
    """Compute contrasts within sentence before sign exchange. Sizes are repeated measures."""
    expected = {(i, h, k, s) for i in range(24) for h in SIZES for k in CONDITIONS for s in STAGES}
    if scores.keys() != expected:
        raise ValueError("Incomplete set of methods, sizes or layouts")

    def value(page, size, mode, stage="raw", metric="track"):
        return int(scores[page, size, mode, stage][metric])

    for a, b in LAYOUT_TESTS:
        yield effect((sum(value(i, h, b)-value(i, h, a) for h in SIZES)
                      for i in range(24)), b+"_minus_"+a)
    yield effect((sum(value(i, 16, k)-value(i, 11, k) for k in CONDITIONS)
                  for i in range(24)), "larger_type")
    for metric in ("track", "normal", "edits"):
        sign = -1 if metric == "edits" else 1
        yield effect((sign*sum(value(i, h, k, "residual", metric)-value(i, h, k, "raw", metric)
                               for k in CONDITIONS for h in SIZES) for i in range(24)), "repair_"+metric)


def summarize(design, records, model):
    totals = defaultdict(Counter)
    scores, grids = {}, defaultdict(set)
    if len(design) != 240 or len(records) != 480:
        raise ValueError("Expected 240 text pairs")
    for s in design:
        page, size, mode = s["page"], s["size"], s["mode"]
        face = s["record"]["face"]
        pair = {form: records[p] for form, p in s["paths"].items()}
        for row in pair.values():
            grids[page, size, mode == "tight"].add(tuple(row["grid"]))
        for stage in STAGES:
            results = {k: v["texts"][stage] for k, v in pair.items()}
            stats = indicators(s["record"], mode, results)
            scores[page, size, mode, stage] = stats
            for group in ("all", face):
                for typ in ("all", str(size)):
                    for layout in ("all", mode):
                        totals[group, typ, layout, stage].update(stats)
    if len(grids) != 96 or any(len(s) != 1 for s in grids.values()):
        raise ValueError("The native grid changed within a layout contrast")
    rows = [dict(model=model, font=g, size=h, layout=k, stage=m, **c, cer=c["edits"]/c["chars"])
            for (g, h, k, m), c in sorted(totals.items())]
    return rows, [dict(model=model, **r) for r in measures(scores)]

"""Cross an interior letter and the span reserved for it in the adjacent printed context."""

from __future__ import annotations

from collections import defaultdict
from math import ceil, floor
from statistics import fmean

import numpy as np
from PIL import Image, ImageDraw

from . import printed_pairs as printout
from .paired_blocks import holm
from .spelling_history import paired


KEYS = ("O", "X")
MONO = "consola.ttf"
TERMS = ("natural", "glyph", "spacing", "empty", "joint", "interaction", "center", "gap_scale")


def changed(record):
    printout.validate(record)
    o, x = (record[k] for k in printout.FORMS)
    j, = [i for i, (a, b) in enumerate(zip(o, x, strict=True)) if a != b]
    if not 0 < j < len(o)-1:
        raise ValueError("Need letters on both sides")
    return o[:j], {"O": o[j], "X": x[j]}, o[j+1:]


def large(record):
    _, pair, _ = changed(record)
    return set(pair.values()) in ({"m", "n"}, {"w", "v"})


def layout(record, font, render):
    left_part, letters, right_part = changed(record)
    scale = printout.SCALE
    size, color = printout.RENDER[render]
    native, rect, _ = printout.render(record, font, render)
    x0, y0, x1, y1 = rect
    width, height = native["normal"].size
    em = scale*size
    background = Image.new("L", (width*scale, height*scale), 255)
    draw = ImageDraw.Draw(background)
    span = max(font.getlength(record[k]) for k in printout.FORMS)
    for i, line in enumerate(record["lines"]):
        y = int((1.75 + 1.5*i)*em)
        if "{}" in line:
            a, b = line.split("{}")
            left, base = em+font.getlength(a), y
            draw.text((em, y), a, font=font, anchor="ls", fill=0)
            draw.text((left+span, y), b, font=font, anchor="ls", fill=0)
        else:
            draw.text((em, y), line, font=font, anchor="ls", fill=0)
    widths = {k: round(font.getlength(c)/scale) for k, c in letters.items()}
    small, big = min(widths.values()), max(widths.values())
    start = round((left + font.getlength(left_part))/scale+(big-small)/2)
    end = start+small
    if not x0 < start < end < x1:
        raise ValueError("Unusable target strip")
    empty = np.asarray(printout.raster(background, color))
    bands = {"_": empty[y0:y1, start:end]}
    if np.min(bands["_"]) != 255:
        raise ValueError("Non-target text inside the strip")
    for k, c in letters.items():
        w = max(1, round(font.getlength(c)))
        tile = Image.new("L", (w, height*scale), 255)
        ImageDraw.Draw(tile).text((0, base), c, fill=0, font=font, anchor="ls")
        resized = tile.resize((small*scale, height*scale), Image.Resampling.LANCZOS)
        bands[k] = np.asarray(printout.raster(resized, color))[y0:y1]
    if np.array_equal(bands["O"], bands["X"]):
        raise ValueError("No visible change")
    views = {"O": native["normal"], "X": native["altered"]}
    for side in KEYS:
        gap = widths[side]-small
        for phase, pad in enumerate((floor(gap/2), ceil(gap/2))):
            sheet = background.copy()
            painter = ImageDraw.Draw(sheet)
            painter.text(((start-pad)*scale, base), left_part, fill=0, font=font, anchor="rs")
            painter.text(((end+gap-pad)*scale, base), right_part, fill=0, font=font, anchor="ls")
            pixels = np.asarray(printout.raster(sheet, color))
            for letter, patch in bands.items():
                output = pixels.copy()
                output[y0:y1, start:end] = patch
                views[f"{letter}{side}{phase}"] = Image.fromarray(output)
    region = [start, y0, end, y1]
    validate(views, region, rect, widths)
    return views, dict(strip=region, box=list(rect), widths=widths, letters=letters)


def validate(views, strip, box, widths):
    """Check equality on final 8-bit RGB pixels including all antialiasing and padding."""
    x0, y0, x1, y1 = box
    a, b, c, d = strip
    pixels = {k: np.asarray(v) for k, v in views.items()}
    if len({v.shape for v in pixels.values()}) != 1 or len(pixels) != 14:
        raise ValueError("Incomplete factorial")
    for v in pixels.values():
        change = v != pixels["O"]
        if np.count_nonzero(change[y0:y1, x0:x1]) != np.count_nonzero(change):
            raise ValueError("Modified unrelated text")
    for slot in KEYS:
        for phase in "01":
            blank = pixels["_"+slot+phase]
            for k in (*KEYS, "_"):
                pic = pixels[k+slot+phase]
                changed = pic != blank
                core = pic[b:d, a:c]
                if (not np.array_equal(core, pixels[k+"O0"][b:d, a:c]) or
                        np.count_nonzero(changed[b:d, a:c]) != np.count_nonzero(changed)):
                    raise ValueError("Disputed letter not isolated")
                if (widths["O"] == widths["X"]) != np.array_equal(pixels[k+"O"+phase], pixels[k+"X"+phase]):
                    raise ValueError("Unexpected spacing change")


def effects(scores, widths):
    """One averaged contrast for one passage in one font and rendering."""
    z = {g+s: fmean(scores[g+s+p] for p in "01") for g in (*KEYS, "_") for s in KEYS}
    glyph = ((z["XX"]-z["OX"])+(z["XO"]-z["OO"]))/2
    spacing = ((z["XX"]-z["XO"])+(z["OX"]-z["OO"]))/2
    return dict(natural=scores["X"]-scores["O"], glyph=glyph, spacing=spacing,
                empty=z["_X"]-z["_O"], joint=z["XX"]-z["OO"],
                interaction=z["XX"]-z["XO"]-z["OX"]+z["OO"],
                center=fmean((z["XX"], z["OX"], z["XO"], z["OO"])),
                gap_scale=abs(widths["X"]-widths["O"]))


def summarize(model, trials, seed):
    groups = defaultdict(lambda: defaultdict(list))
    if len(trials) != 240 or len({t["id"] for t in trials}) != 240:
        raise ValueError("Expected 20 passages by four fonts by three renderings")
    for row in trials:
        main = "wide" if row["wide"] else "small"
        subsets = ["mono", main+"_mono"] if row["face"] == MONO else [
            main, main+"_"+row["face"], main+"_"+row["render"]
        ]
        for subset in subsets:
            for term in TERMS:
                groups[subset, term][row["page"]].append(row[term])
    for (subset, term), obs in sorted(groups.items()):
        if len(set(map(len, obs.values()))) != 1:
            raise ValueError("Unbalanced passage weights")
        paired_values = [fmean(v) for _, v in sorted(obs.items())]
        primary = subset == "wide" and term in ("spacing", "empty")
        yield dict(model=model, subset=subset, term=term, primary=primary,
                   count=sum(map(len, obs.values())), **paired(paired_values, seed))


def adjust(rows, models):
    main = [r for r in rows if r["primary"]]
    expected = {(m, t) for m in models for t in ("spacing", "empty")}
    if (len(main) != len(expected) or {(r["model"], r["term"]) for r in main} != expected
            or any((r["n"], r["count"]) != (8, 72) for r in main)):
        raise ValueError("Incomplete spacing comparisons")
    for r, corrected in zip(main, holm([r["sign_p"] for r in main]), strict=True):
        r["p_holm"] = corrected
    return rows

"""Outside-font check of a fixed transcription rule, with the disputed word shown once or twice."""

from collections import Counter, defaultdict
from math import ceil, floor

from PIL import Image, ImageDraw
import numpy as np

from . import printed_pairs as pair
from .behavior import distance
from .paired_blocks import exchange


POINTS = 12
MODES = ("tight", "blank", "other", "mirror", "repeat_O", "repeat_X")
VALID = tuple(k for k in MODES if k != "mirror")
STAGES = ("raw", "residual", "support")
FORMS = {"O": "normal", "X": "altered"}
LAYOUTS = (("tight", "blank"), ("blank", "other"), ("mirror", "other"))


def anchors(line):
    a, b = line.split("{}")
    return pair.LETTERS.findall(a)[-1], pair.LETTERS.findall(b)[0]


def transcript(record, first, mode):
    a = record["line"].format(record[FORMS[first]])
    if mode in ("tight", "blank"):
        return a
    if mode not in VALID:
        raise ValueError("No whole-page text for a reflected context")
    b = record["control"] if mode == "other" else record[FORMS[mode[-1]]]
    return " ".join([a, record["middle"], record["last"].format(b)])


def check(record):
    a, b = anchors(record["line"]), anchors(record["last"])
    texts = [record["line"], record["middle"], record["last"].format(record["control"])]
    if (a == b or pair.validate(dict(record, lines=texts)) != a
            or record["control"] in {record["normal"], record["altered"]}):
        raise ValueError("Need a distinct neutral context and unambiguous anchors")
    for form in FORMS:
        for mode in VALID:
            s = transcript(record, form, mode)
            if pair.target(s, a) != record[FORMS[form]]:
                raise ValueError("Ambiguous first word")
            expected = (record[FORMS[mode[-1]]] if mode.startswith("repeat") else
                        record["control"] if mode == "other" else None)
            if pair.target(s, b) != expected:
                raise ValueError("Ambiguous second word")


def render(record, font):
    check(record)
    size = POINTS
    scale = pair.SCALE
    em = size*scale
    if font.size != em:
        raise ValueError("Different rendering size")
    pitch = ceil(1.4*size)

    def layout(line, include_other):
        prefix, suffix = line.split("{}")
        keys = ("normal", "altered", "control") if include_other else ("normal", "altered")
        span = max(font.getlength(record[k]) for k in keys)
        x = em+font.getlength(prefix)
        return (x, span, prefix, suffix), x+span+font.getlength(suffix)

    first, end1 = layout(record["line"], False)
    last, end2 = layout(record["last"], True)
    width = size+ceil(max(end1, end2, em+font.getlength(record["middle"]))/scale)

    def strip(chunks):
        im = Image.new("L", (width*scale, pitch*scale), 255)
        brush = ImageDraw.Draw(im)
        for x, text in chunks:
            brush.text((x, em), text, font=font, anchor="ls", fill=0)
        v = np.asarray(pair.raster(im, True))
        if v[[0, -1]].min() < 235:
            raise ValueError("Clipping at the edge of a text line")
        return v

    def printed(place, word):
        x, span, before, after = place
        start = x+(span-font.getlength(word))/2
        return strip([(em, before), (start, word), (x+span, after)])

    middle = strip([(em, record["middle"])])
    blank = np.full((2*pitch, width, 3), 255, dtype=np.uint8)
    below = {"other": np.vstack([middle, printed(last, record["control"])])}
    below["mirror"] = below["other"][:, ::-1]
    for k, name in FORMS.items():
        below["repeat_"+k] = np.vstack([middle, printed(last, record[name])])
    pages = {}
    for k, name in FORMS.items():
        target = printed(first, record[name])
        pages[k, "tight"] = Image.fromarray(target)
        for mode, content in dict(blank=blank, **below).items():
            pages[k, mode] = Image.fromarray(np.vstack([blank, target, content]))
    ranges = [[floor(x/scale)-3, ceil((x+span)/scale)+3] for x, span, *_ in (first, last)]
    verify(pages, pitch, ranges)
    return pages, pitch, ranges


def verify(pages, pitch, ranges):
    if pages.keys() != {(k, m) for k in FORMS for m in MODES}:
        raise ValueError("Missing test condition")
    v = {k: np.asarray(im) for k, im in pages.items()}

    def difference(a, b, y, columns):
        top, bottom = y*pitch, (y+1)*pitch
        left, right = columns
        if a.shape != b.shape or not 0 <= left < right <= a.shape[1]:
            raise ValueError("Changed dimensions")
        mask = (a != b).any(2)
        if not 0 < mask.sum() == mask[top:bottom, left:right].sum():
            raise ValueError("Altered pixels outside the chosen word")

    for mode in MODES:
        difference(v["O", mode], v["X", mode], 0 if mode == "tight" else 2, ranges[0])
    for k in FORMS:
        for m in MODES[1:]:
            top, center, end = np.split(v[k, m], (2*pitch, 3*pitch))
            if (len(end) != 2*pitch or not np.array_equal(center, v[k, "tight"]) or top.min() != 255
                    or (m == "blank" and end.min() != 255)):
                raise ValueError("Target pixels or padding changed")
        if not np.array_equal(v[k, "other"][3*pitch:, ::-1], v[k, "mirror"][3*pitch:]):
            raise ValueError("Mirror control changed the underlying ink")
        difference(v[k, "repeat_O"], v[k, "repeat_X"], 4, ranges[1])
        for m in ("repeat_O", "repeat_X"):
            if not np.array_equal(v[k, m][:4*pitch], v[k, "other"][:4*pitch]):
                raise ValueError("Changed intervening line")


def outcomes(record, data):
    if data.keys() != {(k, m) for k in FORMS for m in MODES}:
        raise ValueError("Need a complete set of transcripts")
    first, second = anchors(record["line"]), anchors(record["last"])
    o, x = record["normal"], record["altered"]
    scores, first_word, second_word = {}, {}, {}
    for m in MODES:
        observed = []
        z = Counter(pairs=1, pages=2, assessed=0, edits=0, chars=0, perfect=0)
        for f in FORMS:
            s = pair.normalize(data[f, m])
            observed.append(s)
            first_word[f, m] = pair.target(s, first)
            second_word[f, m] = pair.target(s, second)
            if m in VALID:
                gt = transcript(record, f, m)
                z.update(assessed=1, edits=distance(gt, s), chars=len(gt), perfect=gt == s)
        a, b = (first_word[k, m] for k in FORMS)
        z.update(track=a == o and b == x, normal=a == o, altered=b == x, both_normal=a == b == o,
                 both_altered=a == b == x, missing=a is None or b is None, identical=observed[0] == observed[1])
        scores[m] = z

    def both(k, later):
        mode = "repeat_"+later
        return first_word[k, mode] == record[FORMS[k]] and second_word[k, mode] == record[FORMS[later]]

    contrasts = Counter(blocks=1, swap=both("O", "X") and both("X", "O"),
                        all_four=all(both(k, h) for k in FORMS for h in FORMS),
                        regular=both("O", "O"), altered=both("X", "X"))
    for f in FORMS:
        a, b = first_word[f, "repeat_O"], first_word[f, "repeat_X"]
        contrasts.update(queries=1, changed=a != b, earlier_OX=a == o and b == x,
                         earlier_XO=a == x and b == o, missing=a is None or b is None)
    return scores, contrasts


def tests(by_page, model):
    def single(name, totals):
        counts = Counter()
        for i, value in totals:
            counts[i] += int(value)
        if counts.keys() != set(range(24)):
            raise ValueError("Missing independent text group")
        diff = list(counts.values())
        return dict(model=model, test=name, n=len(diff), wins=sum(x > 0 for x in diff),
                    losses=sum(x < 0 for x in diff), net=sum(diff), exact=exchange(diff))

    for before, after in LAYOUTS:
        yield single(after+"_minus_"+before, (
            (i, t["raw"][after]["track"]-t["raw"][before]["track"]) for i, t, _ in by_page))
    yield single("later_influence", ((i, c["raw"]["earlier_OX"]-c["raw"]["earlier_XO"])
                                     for i, _, c in by_page))
    for ref in ("raw", "residual"):
        for metric in ("track", "normal", "edits"):
            sign = -1 if metric == "edits" else 1
            yield single("support_vs_"+ref+"_"+metric, (
                (i, sign*sum(t["support"][m][metric]-t[ref][m][metric] for m in VALID))
                for i, t, _ in by_page))
        yield single("support_vs_"+ref+"_swap", (
            (i, c["support"]["swap"]-c[ref]["swap"]) for i, _, c in by_page))


def summarize(samples, records, model):
    if len(samples) != 48 or len(records) != 576:
        raise ValueError("Expected twelve images for each word in each face")
    totals, swaps = defaultdict(Counter), defaultdict(Counter)
    batches = []
    for s in samples:
        values = {(k, m): records[s["paths"][k][m]] for k in FORMS for m in MODES}
        for tight in (True, False):
            grids = {tuple(v["grid"]) for (_, m), v in values.items() if (m == "tight") == tight}
            if len(grids) != 1:
                raise ValueError("Within-condition grid drift")
        text, crossed = {}, {}
        for name in STAGES:
            texts = {k: x["texts"][name] for k, x in values.items()}
            scores, changes = outcomes(s["record"], texts)
            text[name], crossed[name] = scores, changes
            for group in ("all", s["face"]):
                swaps[group, name].update(changes)
                for mode in MODES:
                    totals[group, mode, name].update(scores[mode])
                    if mode in VALID:
                        totals[group, "readable", name].update(scores[mode])
        batches.append((s["page"], text, crossed))
    table = [dict(model=model, font=f, layout=m, method=n, **z, cer=z["edits"]/z["chars"] if z["chars"] else None)
             for (f, m, n), z in sorted(totals.items())]
    repeat = [dict(model=model, font=f, method=n, **z) for (f, n), z in sorted(swaps.items())]
    return table, repeat, list(tests(batches, model))

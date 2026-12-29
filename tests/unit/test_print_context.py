from collections import Counter
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFont

from ocr_mech.metrics import print_context as ctx


RECORDS = json.loads((Path(__file__).resolve().parents[2]/"configs/datasets/print_context.json").read_text())["records"]


def test_balanced_without_reusing_target():
    counts = Counter()
    assert len({r[k] for r in RECORDS for k in ctx.paired.FORMS}) == 48
    for row in RECORDS:
        ctx.check(row)
        a, b = (row[k] for k in ctx.paired.FORMS)
        change, = [x+y for x, y in zip(a, b, strict=True) if x != y]
        counts[row["face"], change] += 1
    assert len(counts) == 24
    assert all(counts[f, v[::-1]] == n == 1 for (f, v), n in counts.items())


def test_both_partners_must_keep_the_center_and_identical_flanks():
    font = ImageFont.load_default(size=16*ctx.paired.SCALE)
    pages, height, span = ctx.render(RECORDS[0], font, 16)
    assert ctx.verify(pages, height, span) > 0
    corrupt = pages.copy()
    pix = np.array(pages["above", "normal"])
    pix[2*height, 1] = 0
    corrupt["above", "normal"] = Image.fromarray(pix)
    with pytest.raises(ValueError, match="central"):
        ctx.verify(corrupt, height, span)
    corrupt = pages.copy()
    corrupt["below", "altered"] = pages["blank", "altered"]
    with pytest.raises(ValueError, match="following"):
        ctx.verify(corrupt, height, span)


def test_unique_position_and_whole_transcript_are_separate():
    r = RECORDS[0]
    x = {k: " ".join(ctx.lines(r, "both")).format(r[k]) for k in ctx.paired.FORMS}
    assert ctx.indicators(r, "both", x)["perfect"]
    modified = dict(x, normal=" ".join(x["normal"].split()[1:]))
    summary = ctx.indicators(r, "both", modified)
    assert summary["track"] and summary["central"] and not summary["perfect"]
    assert summary["edits"] > 0
    copied = ctx.indicators(r, "both", dict(x, altered=x["normal"]))
    assert copied["both_normal"] and copied["identical"] and not copied["track"]
    clipped = ctx.indicators(r, "both", dict(x, altered=r["altered"]))
    assert clipped["missing"] and not clipped["track"]
    with pytest.raises(ValueError, match="Ambiguous"):
        ctx.check(dict(r, context=["The spare part started slowly.", *r["context"][1:]]))


def test_layout_contrasts_keep_replicates_together():
    scores = {(i, h, layout, step): dict(track=layout == "above", normal=True, edits=0)
              for i in range(24) for h in ctx.SIZES for layout in ctx.CONDITIONS for step in ctx.STAGES}
    metrics = {x["test"]: x for x in ctx.measures(scores)}
    assert len(metrics) == 9
    m = metrics["above_minus_blank"]
    assert m["net"] == 48 and m["wins"] == 24
    assert m["exact"] == 2**-23
    assert metrics["below_minus_above"]["net"] == -48
    assert metrics["repair_normal"]["exact"] == 1
    scores.popitem()
    with pytest.raises(ValueError, match="Incomplete"):
        list(ctx.measures(scores))

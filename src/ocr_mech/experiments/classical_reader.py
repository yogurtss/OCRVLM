"""Single-image entry point. No manifests, word boxes or ground truth required."""

from functools import cached_property
from pathlib import Path
from time import perf_counter

from ..interventions import (
    classical_local,
    classical_vote,
    glyph_doubles,
    hanzi_review,
    hanzi_vote,
    printed_words,
    visual_decode,
    word_branches,
)
from ..metrics.glyph_evidence import GlyphReader
from ..metrics.hanzi_cells import HanziBank
from . import classical

METHODS = (
    *visual_decode.STATIC,
    *visual_decode.REPLAY,
    "sequential",
    "double_strict",
    "lines_protect",
    "pp6_protect",
    "pp6_local",
    "hanzi_guided",
    "hanzi_vote",
)


class ClassicalReader:
    def __init__(self, cfg, model, device, fonts, hanzi_fonts=()):
        self.ctx = classical.reader(cfg, model, device)
        self.limit = cfg["runtime"]["max_new_tokens"]["text"]
        self.cfg = cfg
        self.fonts = fonts
        self.hanzi_fonts = hanzi_fonts

    @cached_property
    def engine(self):
        return GlyphReader(self.fonts)

    @cached_property
    def hanzi(self):
        return HanziBank(self.hanzi_fonts)

    @cached_property
    def pp6(self):
        from ..adapters.ctc import LineCTC

        return LineCTC(self.cfg["optional_methods"]["evidence_lines"]["root"], "cpu")

    def _line_vote(self, image, source, method):
        lines = []
        for _, _, crop in printed_words.panels(image):
            if method == "lines_protect":
                line = classical.observe(self.ctx, crop, self.limit)["pred"]
            else:
                line = self.pp6.read(crop)[0]
            lines.append(line)
        extra = "\n".join(lines)
        edits = classical_vote.verify(image, source, extra, self.engine.words)
        if method == "pp6_local" and not edits:
            choices = classical_local.inspect(image, source, extra, self.engine.words)
            pred = classical_local.apply(source, choices)
            ids = word_branches.enc(self.ctx, pred)
            refused = not ids or len(ids) >= self.limit
            return {
                "pred": source if refused else pred,
                "edits": []
                if refused
                else [e for e in choices if classical_vote.accept(e, "confirm")],
                "alternative": extra,
                "line_calls": len(lines),
                "refused": refused,
                "local_fallback": True,
            }
        accepted = [e for e in edits if classical_vote.accept(e, "protect")]
        result = visual_decode.finish(self.ctx, source, accepted, self.limit)
        return dict(**result, alternative=extra, line_calls=len(lines))

    def _chinese(self, image, draft, method):
        cells = self.hanzi.read(image)
        source = draft["pred"]
        if method == "hanzi_guided":
            result = hanzi_review.review(self.ctx, image, draft, cells, self.limit)
            pred = result["texts"]["guided"]
            return {
                "pred": pred,
                "edits": [e for e in result["edits"] if pred[e["start"]] == e["new"]],
                "templates": cells["pred"],
                "candidates": result["edits"],
                "scores": result["scores"],
            }
        other = self.pp6.read(image)[0]
        pred = hanzi_vote.select(source, other, cells["pred"])
        return {
            "pred": pred,
            "edits": [
                {"start": i, "old": a, "new": b}
                for i, (a, b) in enumerate(zip(source, pred, strict=True))
                if a != b
            ],
            "templates": cells["pred"],
            "alternative": other,
        }

    def read(self, image, method="guided"):
        if method not in METHODS:
            raise ValueError(f"Unknown method {method}")
        start = perf_counter()
        im = image.convert("RGB")
        draft = classical.observe(self.ctx, im, self.limit)
        source = draft["pred"]
        if draft["truncated"] or not source or "\ufffd" in source:
            outcome = {"pred": source, "refused": True}
        elif method.startswith("hanzi_"):
            outcome = self._chinese(im, draft, method)
        elif method in ("pp6_protect", "lines_protect", "pp6_local"):
            outcome = self._line_vote(im, source, method)
        else:
            glyphs = self.engine.inspect(im, source)
            mode = "guided" if method == "double_strict" else method
            outcome = visual_decode.search(self.ctx, im, draft, glyphs, self.limit, mode=mode)
            if method == "double_strict" and not outcome["refused"]:
                previous = outcome["edits"]
                extra = glyph_doubles.additions(im, glyphs, previous, self.engine.words)
                kept = [e for e in extra if e["robust"] and e["ink"] >= 0.90]
                edits = sorted([*previous, *kept], key=lambda e: e["start"])
                final = visual_decode.finish(self.ctx, source, edits, self.limit)
                if not final["refused"]:
                    outcome.update(final, doubles=kept)
            outcome["matched"] = len(glyphs["words"])
            if glyphs.get("layout"):
                outcome["template_font"] = Path(self.fonts[glyphs["layout"]["face"]]).name
        return {
            "original": source,
            "truncated": draft["truncated"],
            "method": method,
            "seconds": perf_counter() - start,
            **outcome,
        }

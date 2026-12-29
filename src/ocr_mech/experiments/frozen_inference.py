"""Read a user-specified region without loading any benchmark rows or references."""

from pathlib import Path

import torch
from PIL import Image

from ..adapters.context_lines import line_context
from ..adapters.ctc import LineCTC
from ..interventions import (
    aligned_words, block_check, grid_choice, local_line, paragraph_edge, paragraph_prefix,
    paragraph_rows, revised_review, scope_review, word_length, word_literal, word_repair, word_support,
)
from ..interventions.word_views import compact
from .benchmark import Decoder
from .matrix import dependencies, plan


ALIGNED = ("aligned_local", "aligned_local_confirmed")
GRID = ("protected", *grid_choice.POLICIES)
THIRD_READING = ("third_equal", "third_confirmed", "local_bc", "local_letters")
REGION = ("baseline", "document_evidence", "document_guard", "document_extent", *GRID)
PARAGRAPH = {
    paragraph_prefix.SINGLE: ["baseline"],
    paragraph_rows.METHOD: ["baseline"],
    block_check.METHOD: ["document_extent", "paragraph_coverage", "printed_agreement"],
    **{k: ["document_evidence", "paragraph_coverage"] for k in paragraph_prefix.HYBRID},
    "edge_only": ["document_evidence"],
    "edge_extent": ["document_extent"],
    "paragraph_scope": ["document_extent", "paragraph_coverage"],
    "paragraph_review": ["document_evidence", "paragraph_coverage", "printed_agreement"],
}
TABLE_CHECKS = ("document_evidence_preserve", "document_extent_preserve")
METHODS = {
    "line": (
        "baseline", "line_prefilter", "clipped_line", "ruled_line", "cover_lines",
        "evidence_lines", "clipped_both", "ruled_both", "filtered_fields", "grid_line", "grid_fields",
        "spanning_line", "spanning_fields", "local_line",
    ),
    "word": (
        "baseline", "gap", "separated", "confirmed", "confirmed_insert", "confirmed_edit",
        *word_support.SINGLE, *word_support.HYBRID, *word_literal.METHODS, *ALIGNED,
    ),
    "paragraph": REGION + ("printed_agreement", "paragraph_coverage", *PARAGRAPH),
    "formula": REGION + ("formula_phase",),
    "table": REGION + TABLE_CHECKS,
}
METHODS = {scope: (*names, "review", "revised") for scope, names in METHODS.items()}


def steps(cfg, model, scope, method):
    """Register optional methods, excluding the benchmark's unconditional comparison arm."""
    if method not in METHODS.get(scope, ()):
        raise ValueError(f"Invalid scope/method {scope}/{method}. Choices {METHODS.get(scope)}")
    if model not in ("paddle16", "paddle18", "ovis"):
        raise ValueError(f"Unsupported model {model!r}")
    method = revised_review.resolve(scope, method)
    targets = [method]
    if scope == "word" or method == "local_line":
        targets = ["baseline"]
    elif method in GRID:
        targets = ["document_extent" if method in THIRD_READING else "document_evidence"]
    elif method in PARAGRAPH:
        targets = PARAGRAPH[method]
    elif method in TABLE_CHECKS:
        targets = [method.removesuffix("_preserve")]
    ordered = plan(cfg, [model], targets)[model]
    needed = set(targets)
    for name in reversed(ordered):
        if name in needed:
            needed.update(dependencies(name, cfg["methods"][name]))
    if needed.difference(ordered):
        raise ValueError(f"Unavailable dependencies {needed.difference(ordered)}")
    return [key for key in ordered if key in needed]


class FrozenReader:
    """One scope and one method per reader. Only the weights persist between crops."""

    def __init__(self, cfg, model, scope, method, device="cuda:0"):
        self.steps = steps(cfg, model, scope, method)
        self.model, self.scope, self.request = model, scope, method
        self.method = revised_review.resolve(scope, method)
        self.task = scope if scope in ("formula", "table") else "text"
        spec = cfg["models"][model]
        self.root = None
        if self.method in (paragraph_prefix.SINGLE, paragraph_rows.METHOD, block_check.METHOD):
            self.zoom = cfg["optional_methods"]["paragraph_coverage"]
            self.limit = cfg["runtime"]["max_new_tokens"]["text"]
        if self.method == "local_line":
            self.limit = cfg["runtime"]["max_new_tokens"]["text"]
        if scope == "word":
            self.context = line_context(spec, cfg["runtime"], device)
            net = self.context.model
            self.word_ctc = None
            if self.method in word_support.HYBRID or self.method in ('gap_once', 'literal_gap'):
                self.root = cfg["optional_methods"]["evidence_lines"]["root"]
                self.word_ctc = LineCTC(self.root, device)
        else:
            self.decoder = Decoder(cfg, spec, device)
            net = self.decoder.adapter.model
            if self.task == "text":
                for key in self.steps:
                    opts = cfg["methods"][key]
                    root = opts.get("primary", opts).get("root")
                    if root:
                        if self.root and root != self.root:
                            raise ValueError("Expected one shared PP6 checkpoint")
                        self.root = root
                if self.root:
                    self.decoder.line_ctc = LineCTC(self.root, device)
                    self.decoder.line_root = self.root
        if net.training or any(p.requires_grad for p in net.parameters()):
            raise ValueError("Expected a frozen model in evaluation mode")

    def _word(self, path):
        with Image.open(path) as f:
            image = f.convert("RGB")
        if self.method in word_literal.METHODS:
            return word_literal.transcribe(self.context, image, self.word_ctc, self.method)
        if self.method in word_support.HYBRID:
            return word_support.transcribe(self.context, image, self.word_ctc, self.method)
        details = {}
        if self.method == "baseline":
            raw = next(self.context.greedy(self.context.prepare([image], "text"), limit=48))
            pred = compact(raw["pred"])
        else:
            reads = word_repair.observe(self.context, image, limit=48)
            raw = reads["raw"]
            if self.method in ALIGNED:
                pair = aligned_words.proposal(reads)
                obs = aligned_words.observe(self.context, image, pair) if pair else None
                pred = aligned_words.decide(reads, obs)["aligned_local"]
                if self.method == "aligned_local_confirmed":
                    if pred != word_repair.choices(reads)["confirmed"]:
                        pred = compact(raw["pred"])
                details = dict(
                    transformed_views=5,
                    verification_views=9 if obs and "skipped" not in obs else 0,
                )
            else:
                policy = word_support if self.method in word_support.SINGLE else word_length
                pred = policy.choices(reads)[self.method]
        return dict(
            pred=pred, original=compact(raw["pred"]), original_at_limit=raw["truncated"], **details
        )

    def _region(self, path):
        if self.method == "local_line":
            # Use the native text runtime, but never generate the raw comparison arm.
            adapter = self.decoder.adapter
            ctx = line_context({"arch": adapter.arch}, self.decoder.cfg["runtime"],
                               adapter.device, adapter=adapter)
            with Image.open(path) as f:
                item = local_line.read_line(ctx, f.convert("RGB"), self.limit)
            info = {k: v for k, v in item.items() if k not in {"pred", "ids"}}
            return dict(pred=item["pred"], trace={"local_line": info})
        row = dict(task=self.task, sample_id="crop", source="unknown", quadrant="unknown")
        cache = {}
        for key in self.steps:
            cache[key] = self.decoder.predict(path, row, key, cache)
        trace = {
            key: {k: record[k] for k in ("at_limit", "masked_input", "reason", "route", "triggers")
                  if k in record}
            for key, record in cache.items()
        }
        if self.method in GRID:
            second = cache["document_evidence"]
            pred = grid_choice.variants(
                self.task, cache["baseline"], second, cache.get("document_extent", second)
            )[self.method]
        elif self.method in (paragraph_rows.METHOD, block_check.METHOD):
            with Image.open(path) as f:
                image = f.convert("RGB")
                log = paragraph_rows.observe(
                    self.decoder.adapter, self.decoder.decode, image,
                    cache["baseline"], self.limit, scale=self.zoom["scale"], area=self.zoom["area"],
                )
            choices, trace["paragraph_rows"] = paragraph_rows.choose(cache["baseline"], log)
            if self.method == block_check.METHOD:
                base, spelling = cache["baseline"], cache["printed_agreement"]
                local = block_check.inspect(
                    self.decoder.context, image, base, spelling, limit=self.limit, controls=False
                )
                choices, trace["accepted"] = block_check.choose(
                    image, base, cache["document_evidence"], cache["document_extent"],
                    cache["paragraph_coverage"], spelling, log, local,
                )
                trace["spelling_candidates"] = len(local["records"])
                trace["gap_agreements"] = local["variants"]["gap"]["accepted"]
            pred = choices[self.method]
        elif self.method == paragraph_prefix.SINGLE:
            with Image.open(path) as f:
                pred, trace["prefix"] = paragraph_prefix.single(
                    self.decoder.adapter, self.decoder.decode, f.convert("RGB"),
                    cache["baseline"], self.limit, scale=self.zoom["scale"], area=self.zoom["area"],
                )
        elif self.method in paragraph_prefix.HYBRID:
            choices, trace["prefix"] = paragraph_prefix.choose(
                cache["baseline"], cache["paragraph_coverage"], cache["document_evidence"]
            )
            pred = choices[self.method]
        elif self.method == "paragraph_review":
            with Image.open(path) as f:
                pred, trace["accepted"] = scope_review.paragraph(
                    f.convert("RGB"), cache["baseline"], cache["document_evidence"],
                    cache["paragraph_coverage"], cache["printed_agreement"],
                )
        elif self.method in PARAGRAPH:
            with Image.open(path) as f:
                choices, trace["edge_status"] = paragraph_edge.choices(
                    f.convert("RGB"), cache["baseline"], cache["document_evidence"],
                    cache.get("document_extent"), cache.get("paragraph_coverage"),
                )
            pred = choices[self.method]
        elif self.method in TABLE_CHECKS:
            record = cache[self.method.removesuffix("_preserve")]
            pred, checks = scope_review.preserve_table(cache["baseline"], record)
            if checks is not None:
                trace["table_checks"] = checks
        else:
            pred = cache[self.method]["pred"]
        result = dict(pred=pred, trace=trace)
        if "baseline" in cache:
            result["original"] = cache["baseline"]["pred"]
        return result

    @torch.inference_mode()
    def read(self, path: Path):
        """The path is used solely to open pixels. Count actual PP6 forward passes."""
        forwards = 0

        def count(module, args, output):
            nonlocal forwards
            forwards += 1

        handle = None
        if self.root:
            reader = self.word_ctc if self.scope == "word" else self.decoder.line_ctc
            handle = reader.model.register_forward_hook(count)
        try:
            result = self._word(path) if self.scope == "word" else self._region(path)
        finally:
            if handle is not None:
                handle.remove()
        return dict(
            model=self.model, scope=self.scope, method=self.method, requested=self.request,
            pp6_configured=bool(self.root),
            pp6_forwards=forwards, **result,
        )

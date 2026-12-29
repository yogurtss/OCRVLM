"""Dispatch benchmark methods without reloading the model between methods or suites."""

import time
from itertools import chain
from pathlib import Path

import torch
from PIL import Image

from ..adapters.benchmark import BenchmarkModel
from ..interventions.bvce import BVCEConfig, generate_bvce
from ..interventions.dual_channel import DualChannelConfig, generate_dual_channel
from ..interventions.spatial_contrast import (
    build_multichar_mask,
    build_subword_continuation_tables,
    build_table_struct_vocab,
    generate_hncd,
    resolve_eos_ids,
)


def calibrate(context):
    """Exactly the dev offsets used by cec_mini, omitting expensive route interventions."""
    from ..data.context_pairs import formula_stress, quartets
    from ..interventions.context import diagnose
    from .cec_mini import KINDS, calibration

    groups = []
    for rows, images in chain(quartets(), formula_stress()):
        first = rows[0]
        if first["split"] != "dev" or first["kind"] not in KINDS:
            continue
        values = diagnose(context, context.prepare(images, first["task"]), rows)
        groups.append(dict(rows=rows, values=values, sha256=None))
    return calibration(groups, None)


def replay_context(context, batch, base, task, method, limit):
    from ..interventions.context import rerank_formula, rerank_table
    from .cec_table_width import CELL, initial_rows, span
    from .cec_width_replay import repair

    if method == "balanced":
        if task == "formula":
            return rerank_formula(context, batch, base)[0]
        if task == "table":
            return rerank_table(context, batch, context.encode(base), limit)[0] or base
    elif task == "table" and (fields := initial_rows(base)):
        title, _, _, anchor = fields
        body = context.continue_from(batch, context.encode(anchor), limit=limit)
        inferred = len(CELL.findall(body.split("<nl>")[0]))
        rebuilt = span(title, inferred) + body
        if inferred and body.endswith("<nl>") and len(context.encode(rebuilt)) < limit:
            if method == "width_deferred":
                return rebuilt
            return repair(context, batch, base, inferred, limit)
    return base


class Decoder:
    def __init__(self, cfg, spec, device):
        self.cfg = cfg
        self.adapter = BenchmarkModel(spec, cfg["runtime"], device)
        model, tok = self.adapter.model, self.adapter.tok
        size = model.get_output_embeddings().weight.shape[0]
        self.mask = build_multichar_mask(tok, size, spec.get("max_regular_id"))
        self.tables = build_subword_continuation_tables(tok, size, spec.get("max_regular_id"))
        self.struct = build_table_struct_vocab(tok, size)
        self.eos = resolve_eos_ids(model, tok)
        self.context = None
        self.line_ctc = None
        self.line_root = None
        self.offsets = None

    def decode(self, batch, task, limit, method):
        opts = self.cfg["methods"][method].copy()
        engine = opts.pop("engine", "spatial")
        a = self.adapter
        if engine == "heads":
            return a.generate_heads(batch, opts, self.cfg["head_sets"], limit)
        args = (a.model, batch, self.eos, self.mask if opts.pop("multichar_only", True) else None)
        kwargs = dict(
            max_new_tokens=limit,
            tokenizer=a.tok,
            merge_size=a.merge,
            continuation_tables=self.tables,
            struct_vocab=self.struct if task in ("table", "document") else None,
        )
        if engine == "bvce":
            ids, stats = generate_bvce(*args, BVCEConfig(**opts), task=task, **kwargs)
        elif engine == "dual":
            ids, stats = generate_dual_channel(
                *args, DualChannelConfig(**opts), task=task, **kwargs
            )
        elif engine == "spatial":
            ids, changes = generate_hncd(*args, **kwargs, **opts)
            stats = {"triggers": changes}
            if method == "baseline" and a.arch in ("paddle", "ovis"):
                # Re-encoding decoded text can silently change BPE boundaries.
                stats["token_ids"] = ids
        else:
            raise ValueError(engine)
        return a.processor.decode(ids, skip_special_tokens=True), len(ids), stats

    def rerank(self, path, task, method, cache):
        from .cec_coverage import table_diagnostic, text_diagnostic
        from .cec_mini import METHODS, replay, select

        base = cache["baseline"]["pred"]
        pred = base
        if self.cfg["methods"][method]["engine"] == "replay":
            if task in ("formula", "table"):
                with Image.open(path) as image:
                    batch = self.context.prepare([image.convert("RGB")], task)
                limit = self.cfg["runtime"]["max_new_tokens"][task]
                pred = replay_context(self.context, batch, base, task, method, limit)
        elif method in METHODS:
            result = replay(self.context, task, base, path, self.offsets)
            pred = select(result, base)[METHODS.index(method)]
        elif task == "table":
            _, candidates = table_diagnostic(self.context, path, base, self.offsets)
            pred = candidates[int(method == "expanded_cec")]
        elif task == "text":
            alt = cache["hncd_v2_full"]["pred"]
            result = text_diagnostic(self.context, path, base, alt)
            if "m" in result and result["m"] > (
                result["center"] if method == "expanded_cec" else 0
            ):
                pred = alt
        return pred, len(self.context.encode(pred)), {"triggers": int(pred != base)}

    @torch.inference_mode()
    def predict(self, path: Path, row, method, cache):
        task = row["task"]
        limit = self.cfg["runtime"]["max_new_tokens"][task]
        engine = self.cfg["methods"][method].get("engine")
        if engine == "selective" and self.adapter.arch == "ovis" and task != "text":
            raise ValueError("OvisOCR3 span_fusion requires a text-only suite")
        cec = engine in ("cec", "replay")
        view = engine in (
            "view_replay",
            "view_fusion",
            "detail_replay",
            "partition",
            "document_evidence",
            "document_extent",
            "paragraph_coverage",
            "formula_phase",
            "edge_replay",
            "isolated_line",
            "center_read",
            "filtered_fields",
            "printed_agreement",
            "line_evidence",
            "guarded",
            "band_evidence",
            "selective",
            "spectrum",
            "focus",
        )
        if (
            cec
            or engine
            in (
                "partition", "document_evidence", "edge_replay", "isolated_line", "center_read",
                "filtered_fields", "printed_agreement", "line_evidence", "guarded",
                "band_evidence", "selective", "focus",
            )
        ) and self.context is None:
            from ..adapters.context_lines import line_context

            self.context = line_context(
                {"arch": self.adapter.arch},
                self.cfg["runtime"],
                self.adapter.device,
                adapter=self.adapter,
            )
        config = self.cfg["methods"][method]
        root = config.get("primary", config).get("root")
        table_ctc = engine == "band_evidence" or (
            engine == "selective" and self.cfg["methods"][method]["table"].get("reader") == "ctc"
        )
        if (
            engine in (
                "line_evidence", "guarded", "band_evidence", "selective",
                "document_evidence", "isolated_line", "center_read", "printed_agreement",
                "filtered_fields",
            )
            and (task == "text" or (task == "table" and table_ctc))
            and root
            and root != self.line_root
        ):
            from ..adapters.ctc import LineCTC

            self.line_ctc = LineCTC(root, self.adapter.device)
            self.line_root = root
        if engine == "cec" and self.offsets is None:
            self.offsets = calibrate(self.context)
        if not cec:
            with Image.open(path) as image:
                rgb = image.convert("RGB")
                if engine == "line_prompt":
                    from copy import copy

                    if task != "text":
                        raise ValueError("A single-line instruction requires a text suite")
                    prompted = copy(self.adapter)
                    prompted.prompts = dict(self.adapter.prompts, text=config["prompt"])
                    batch = prompted.prepare(rgb, row)
                elif not view and engine != "line_prefilter":
                    batch = self.adapter.prepare(rgb, row)
        cuda = self.adapter.device.startswith("cuda")
        if cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        if cec:
            pred, n, stats = self.rerank(path, task, method, cache)
        elif engine == "printed_agreement":
            from ..interventions.printed_agreement import agree

            base = cache["baseline"]
            if task == "text":
                pred, n, stats = agree(self.context, self.line_ctc, rgb, base, limit)
            else:
                pred, n, stats = base["pred"], base["n_tokens"], dict(triggers=0, reason="task")
        elif engine == "formula_phase":
            from ..interventions.formula_phase import phase_read

            pred, n, stats = phase_read(
                self.adapter, rgb, task, cache["baseline"], limit, self.eos, config["area"]
            )
        elif engine == "view_fusion":
            from ..interventions.view_fusion import two_views

            opts = self.cfg["methods"][method].copy()
            opts.pop("engine")
            pred, n, stats = two_views(
                self.adapter, self.decode, rgb, task, cache["baseline"], limit, **opts
            )
        elif engine == "focus":
            from ..interventions.focus_replay import focus

            opts = self.cfg["methods"][method].copy()
            opts.pop("engine")
            pred, n, stats = focus(self.context, rgb, task, cache["baseline"], limit, **opts)
        elif engine == "spectrum":
            from ..interventions.spectrum import carriers, clean, spectrum_replay

            original = cache["baseline"]
            opts = self.cfg["methods"][method].copy()
            opts.pop("engine")
            if "direct" in opts:
                pred, n = original["pred"], original["n_tokens"]
                peaks = [] if original["at_limit"] else carriers(rgb)
                if peaks:
                    image = clean(rgb, peaks, opts["direct"])
                    pred, n, _ = self.decode(
                        self.adapter.prepare(image, row), task, limit, "baseline"
                    )
                stats = dict(peaks=peaks, triggers=int(pred != original["pred"]))
            else:
                pred, n, stats = spectrum_replay(self.adapter, rgb, task, original, limit, **opts)
        elif engine == "paragraph_coverage":
            from ..interventions.paragraph_coverage import review

            if task == "text":
                pred, n, stats = review(
                    self.adapter, self.decode, rgb, cache["baseline"], limit,
                    scale=config["scale"], area=config["area"],
                )
            else:
                base = cache["baseline"]
                pred, n, stats = base["pred"], base["n_tokens"], dict(route="original", triggers=0)
        elif engine == "document_extent":
            from ..interventions.document_extent import review_region

            if config["parent"] != self.cfg["methods"]["document_evidence"]:
                raise ValueError("Mismatched parent grids")
            pred, n, stats = review_region(
                self.adapter, self.decode, rgb, task, cache["baseline"],
                cache["document_evidence"], limit, grid=config["parent"]["grid"],
            )
        elif engine == "document_evidence":
            from ..interventions.document_evidence import check_region

            pred, n, stats = check_region(
                self.adapter, self.decode, self.context, self.line_ctc, rgb, task,
                cache["baseline"], limit, primary=config["primary"], grid=config["grid"]
            )
            if config.get("guard"):
                from ..interventions.document_guard import guard_grid

                pred, n, stats = guard_grid(
                    task, cache["baseline"], (pred, n, stats), **config["guard"]
                )
        elif engine == "filtered_fields":
            from ..interventions.prefilter_fields import review

            parent = config.get("parent_method", "line_prefilter")
            if task != "text" or config["parent"] != self.cfg["methods"][parent]:
                raise ValueError("Field review requires the matching single-line prefilter")
            pred, n, stats = review(
                self.context, self.line_ctc, rgb, cache[parent], limit,
                primary=config["primary"], width_margin=config["width_margin"],
            )
        elif engine == "center_read":
            from ..interventions.center_strip import center_read

            if task != "text":
                raise ValueError("Center read requires a text-only suite")
            if config.get("fallback"):
                from ..interventions.line_retry import read_single

                pred, n, stats = read_single(
                    self.context, self.line_ctc, rgb, cache["baseline"], limit,
                    retry_only=config.get("retry_only", False),
                    primary=config.get("primary"), width_margin=config.get("width_margin"),
                )
                if "min_border_ratio" in config:
                    from ..interventions.border_ink import verify

                    pred, n, stats = verify(
                        rgb, cache["baseline"], (pred, n, stats),
                        min_ratio=config["min_border_ratio"],
                    )
                    if "rule_threshold" in config:
                        from ..interventions.ruled_paper import veto

                        pred, n, stats = veto(
                            rgb, cache["baseline"], (pred, n, stats), config["rule_threshold"]
                        )
            else:
                pred, n, stats = center_read(
                    self.context, rgb, cache["baseline"], limit, audit=config.get("audit", False)
                )
        elif engine == "isolated_line":
            from ..interventions.isolated_line import isolated_line

            if task != "text":
                raise ValueError("Line isolation requires a text-only suite")
            opts = {k: v for k, v in config.items() if k != "engine"}
            pred, n, stats = isolated_line(
                self.context, self.line_ctc, rgb, cache["baseline"], limit, **opts
            )
        elif engine == "edge_replay":
            from ..interventions.edge_replay import edge_replay

            if task != "text":
                raise ValueError("Edge replay requires a text-only suite")
            opts = self.cfg["methods"][method].copy()
            opts.pop("engine")
            pred, n, stats = edge_replay(self.context, rgb, cache["baseline"], limit, **opts)
        elif engine in ("guarded", "selective"):
            from ..interventions.guarded import guarded_read
            from ..interventions.selective import selective_read

            opts = self.cfg["methods"][method].copy()
            opts.pop("engine")
            opts.pop("root", None)
            second_view = opts.pop("second_view", None)
            policy = selective_read if engine == "selective" else guarded_read
            pred, n, stats = policy(
                self.adapter,
                self.context,
                self.line_ctc,
                rgb,
                task,
                cache["baseline"],
                limit,
                **opts,
            )
            if second_view:
                from ..interventions.document_fusion import review

                pred, n, stats = review(
                    self.adapter,
                    self.decode,
                    rgb,
                    task,
                    cache["baseline"],
                    limit,
                    (pred, n, stats),
                    second_view,
                )
        elif engine in ("partition", "line_evidence", "band_evidence"):
            from ..interventions.line_evidence import line_replay
            from ..interventions.partition import partition_read

            original = cache["baseline"]
            opts = self.cfg["methods"][method].copy()
            opts.pop("engine")
            if engine == "band_evidence":
                from ..interventions.line_matching import read_block

                opts.pop("root")
                if task in ("text", "table"):
                    pred, n, stats = read_block(
                        self.context, self.line_ctc, rgb, original, task, limit, **opts
                    )
                else:
                    pred, n, stats = original["pred"], original["n_tokens"], dict(triggers=0)
            elif task == "text" and engine == "line_evidence":
                opts.pop("root")
                pred, n, stats = line_replay(
                    self.context, self.line_ctc, rgb, original, limit, **opts
                )
            elif task == "text":
                pred, n, stats = partition_read(self.context, rgb, original, limit, **opts)
            else:
                pred, n, stats = original["pred"], original["n_tokens"], dict(triggers=0)
        elif engine == "factorial":
            from ..interventions.factorial import FactorialConfig, factorial_replay

            opts = self.cfg["methods"][method].copy()
            opts.pop("engine")
            pred, n, stats = factorial_replay(
                self.adapter, batch, task, cache["baseline"], limit, FactorialConfig(**opts)
            )
        elif engine == "detail_replay":
            from ..interventions.view_replay import detail_replay

            opts = self.cfg["methods"][method].copy()
            opts.pop("engine")
            pred, n, stats = detail_replay(
                self.adapter, rgb, task, cache["baseline"], cache["bvce_c3e"], limit, **opts
            )
        elif view:
            from ..interventions.view_replay import ReplayConfig, replay

            opts = self.cfg["methods"][method].copy()
            opts.pop("engine")
            pred, n, stats = replay(
                self.adapter, rgb, task, cache["baseline"], limit, ReplayConfig(**opts)
            )
        elif engine == "line_prefilter":
            from ..interventions.line_prefilter import prepare_line

            if task != "text":
                raise ValueError("The line prefilter requires a text-only suite")
            pixels, geometry = prepare_line(
                rgb, min_border_ratio=config["min_border_ratio"],
                rule_threshold=config["rule_threshold"],
            )
            if config.get("protect_grid") and geometry["masked_input"]:
                from ..interventions.cell_grid import detect

                if detect(rgb, min_span=config.get("min_grid_span", 0.0)):
                    pixels = rgb
                    geometry.update(masked_input=False, reason="grid")
            pred, n, stats = self.decode(
                self.adapter.prepare(pixels, row), task, limit, "baseline"
            )
            stats.update(geometry)
        elif engine == "line_prompt":
            pred, n, stats = self.decode(batch, task, limit, "baseline")
        else:
            pred, n, stats = self.decode(batch, task, limit, method)
        if cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if engine == "filtered_fields":
            elapsed += cache[parent]["latency_s"]
        elif engine == "document_extent":
            elapsed += cache["document_evidence"]["latency_s"]
        elif cec or view or engine == "factorial":
            elapsed += cache["baseline"]["latency_s"]
            if engine == "detail_replay":
                elapsed += cache["bvce_c3e"]["latency_s"]
            if cec and task == "text" and "hncd_v2_full" in cache:
                elapsed += cache["hncd_v2_full"]["latency_s"]
        return dict(
            sample_id=row["sample_id"],
            task=task,
            source=row["source"],
            quadrant=row["quadrant"],
            pred=pred,
            n_tokens=n,
            latency_s=round(elapsed, 5),
            at_limit=cache["baseline"]["at_limit"] if cec else n >= limit,
            **stats,
        )

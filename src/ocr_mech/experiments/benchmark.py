"""Dispatch benchmark methods without reloading the model between methods or suites."""

from itertools import chain
from pathlib import Path
import time

from PIL import Image
import torch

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
    from ..data.context_pairs import quartets, formula_stress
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
    from ..interventions.context import rerank_table, rerank_formula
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
        else:
            raise ValueError(engine)
        return a.processor.decode(ids, skip_special_tokens=True), len(ids), stats

    def rerank(self, path, task, method, cache):
        from .cec_mini import METHODS, replay, select
        from .cec_coverage import table_diagnostic, text_diagnostic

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
        cec = engine in ("cec", "replay")
        if cec and self.context is None:
            from ..adapters.context_paddle import ContextPaddle

            self.context = ContextPaddle(
                model=self.adapter.model,
                processor=self.adapter.processor,
                device=self.adapter.device,
            )
        if engine == "cec" and self.offsets is None:
            self.offsets = calibrate(self.context)
        if not cec:
            with Image.open(path) as image:
                batch = self.adapter.prepare(image.convert("RGB"), row)
        cuda = self.adapter.device.startswith("cuda")
        if cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        if cec:
            pred, n, stats = self.rerank(path, task, method, cache)
        else:
            pred, n, stats = self.decode(batch, task, limit, method)
        if cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if cec:
            elapsed += cache["baseline"]["latency_s"]
            if task == "text" and "hncd_v2_full" in cache:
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

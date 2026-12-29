#!/usr/bin/env python3
"""Check spelling in whole-block predictions without access to target words or boxes."""

from argparse import ArgumentParser
from collections import defaultdict
import gc
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image
import torch

from probe_paragraph_rows import COHORTS, Probe
from run_hncd_config import load_config
from score_dataset_metrics import matrix_data
from score_evidence import SETS
from ocr_mech.adapters import context_lines, context_paddle
from ocr_mech.config import digest, read, save
from ocr_mech.experiments import benchmark
from ocr_mech.interventions import (
    block_check, paragraph_edge, printed_agreement, scope_review, word_consensus, word_views,
)
from ocr_mech.metrics import block_check as metrics
from ocr_mech.metrics.dataset_scores import DATASETS, OMNI, REAL, matrix_pair
from ocr_mech.metrics.mini_cases import LOCAL, archive_groups
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.report.evidence_tables import MODELS, write_table


MODULES = (
    block_check, paragraph_edge, printed_agreement, scope_review, word_consensus, word_views,
    context_lines, context_paddle,
)


class BlockProbe(Probe):
    def check(self, suites):
        super().check(suites)
        for suite in suites:
            filename = self.args.matrix / suite / self.model / "run.json"
            self.inputs[str(filename)] = digest(filename)
            methods = read(filename)["methods"]
            for name in ("printed_agreement", "document_evidence", "document_extent"):
                if methods[name] != self.cfg["optional_methods"][name]:
                    raise ValueError(f"Different previous reader for {name}")

    def local(self, image, base, printed):
        budget = self.protocol["runtime"]["max_new_tokens"]["text"]
        if not block_check.checked_edits(base, printed):
            return block_check.inspect(None, image, base, printed, limit=budget, controls=True)
        identity = dict(
            protocol=self.protocol, driver=digest(__file__),
            local=[digest(m.__file__) for m in MODULES], size=list(image.size),
            pixels=sha256(image.tobytes()).hexdigest(), raw=base["pred"], edits=printed["edits"],
        )
        stamp = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        path = self.args.words / self.model / (stamp + ".json")
        if not path.exists() and not self.args.cached:
            if self.net is None:
                self.net = benchmark.Decoder(self.cfg, self.protocol["model"], self.args.device)
            if self.net.context is None:
                self.net.context = context_lines.line_context(
                    self.protocol["model"], self.protocol["runtime"], self.args.device,
                    adapter=self.net.adapter,
                )
            ctx = self.net.context
            if ctx.model.training or any(p.requires_grad for p in ctx.model.parameters()):
                raise ValueError("Expected frozen model")
            result = block_check.inspect(ctx, image, base, printed, limit=budget, controls=True)
            save(path, dict(identity=identity, result=result))
        data = read(path)
        if data["identity"] != identity:
            raise ValueError(f"Different checks at {path}")
        self.inputs[str(path)] = digest(path)
        return data["result"]

    def process(self, row, predictions):
        key = row["sample_id"]
        base, parent, extent, coverage, printed = (
            predictions[name][key] for name in (
                "baseline", "document_evidence", "document_extent", "paragraph_coverage",
                "printed_agreement",
            )
        )
        retry = self.observation(row, base, coverage)
        with Image.open(self.root / row["image"]) as f:
            image = f.convert("RGB")
        local = self.local(image, base, printed)
        variants, route = block_check.choose(
            image, base, parent, extent, coverage, printed, retry, local
        )
        return variants, route, printed, local


def run(args, cfg, inputs):
    if any(len(set(x)) != len(x) for x in (args.models, args.cohorts)):
        raise ValueError("Repeated model or cohort")
    pair = upstream_pairs(args.upstream_root)
    shared = {}
    for model in args.models:
        probe = BlockProbe(args, cfg, model, inputs)
        for cohort in args.cohorts:
            suites = SETS[cohort]
            probe.check(suites)
            rows, systems = matrix_data(args.matrix, model, suites, probe.root, inputs)
            if shared.setdefault(cohort, rows) != rows:
                raise ValueError("Different cases across models")
            groups = defaultdict(list)
            for row in archive_groups(rows) if cohort == "archive" else rows:
                if row["task"] == "text" and row["granularity"] == "block":
                    groups[(DATASETS | LOCAL)[row["source"]]].append(row)
            if not groups:
                raise ValueError("No paragraph observations")
            for dataset, cases in groups.items():
                observations = {}
                for i, row in enumerate(cases, 1):
                    observations[row["sample_id"]] = probe.process(row, systems)
                    if i % 20 == 0 or i == len(cases):
                        print(model, cohort, dataset, i, "of", len(cases), flush=True)
                scorer = pair if dataset in (OMNI, REAL) else matrix_pair
                protocol = {OMNI: "v16", REAL: "v15"}.get(dataset, "local_crop")
                for result in metrics.summarize(cases, observations, scorer):
                    yield dict(cohort=cohort, model=model, protocol=protocol, **result)
        del probe
        gc.collect()
        if not args.cached and args.device.startswith("cuda"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--matrix", type=Path, required=True)
    cli.add_argument("--cohorts", nargs="+", choices=COHORTS, required=True)
    cli.add_argument("--cache", type=Path, default=Path("runs/evidence/paragraph-rows"))
    cli.add_argument("--words", type=Path, default=Path("runs/evidence/block-words"))
    cli.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    cli.add_argument("--upstream-root", type=Path, required=True)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--cached", action="store_true")
    args = cli.parse_args()
    files = (__file__, Path(__file__).with_name("probe_paragraph_rows.py"), args.config,
             metrics.__file__, *(m.__file__ for m in MODULES))
    inputs = {str(k): digest(k) for k in files}
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    print(write_table(run(args, cfg, inputs), args.output), "comparisons")
    save(args.output.with_suffix(".inputs.json"), dict(
        inputs=inputs, revisions=REVISIONS, output=digest(args.output),
    ))

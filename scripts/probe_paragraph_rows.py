#!/usr/bin/env python3
"""Retry incomplete paragraphs, retaining all unchanged cases and native page metrics."""

import argparse
from collections import Counter, defaultdict
import gc
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image
import torch

from run_hncd_config import load_config
from score_dataset_metrics import matrix_data
from score_evidence import SETS
from score_paragraph_prefix import COHORTS
from ocr_mech.config import digest, read, save
from ocr_mech.experiments import benchmark
from ocr_mech.interventions import (
    document_evidence, document_extent, line_scope, paragraph_coverage, paragraph_prefix,
    paragraph_rows as retry, partition, view_replay,
)
from ocr_mech.interventions.line_scope import letters
from ocr_mech.metrics.behavior import distance
from ocr_mech.metrics.dataset_scores import DATASETS, OMNI, REAL
from ocr_mech.metrics.evidence import measure
from ocr_mech.metrics.mini_cases import archive_groups
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.metrics.region_extent import coverage_counts
from ocr_mech.report.evidence_tables import MODELS, write_table


class Probe:
    def __init__(self, args, cfg, model, inputs):
        self.args, self.cfg, self.model, self.inputs = args, cfg, model, inputs
        self.root = Path(cfg["bench_root"])
        self.net = None
        self.options = dict(cfg["optional_methods"]["paragraph_coverage"])
        self.options.pop("engine")
        self.protocol = dict(
            model=cfg["models"][model], runtime=cfg["runtime"], seed=cfg["seed"],
            device=args.device, options=self.options, native=cfg["methods"]["baseline"],
            code=[digest(m.__file__) for m in (
                retry, benchmark, document_evidence, document_extent, paragraph_prefix,
                paragraph_coverage, view_replay, line_scope, partition,
            )],
        )

    def check(self, suites):
        for suite in suites:
            run = read(self.args.matrix / suite / self.model / "run.json")
            if any(run[k] != self.protocol[k] for k in ("model", "runtime", "seed")):
                raise ValueError("Original decoder differs from retry decoder")
            weights = {}
            for key in ("path", "adapter"):
                if key in run["model"]:
                    for path in Path(run["model"][key]).glob("*.safetensors"):
                        st = path.stat()
                        weights[str(path.resolve())] = [st.st_size, st.st_mtime_ns]
            if (not weights or run["local_weights"] != weights
                    or self.protocol.setdefault("weights", weights) != weights):
                raise ValueError("Stale local weights")
            if run["methods"]["baseline"] != self.protocol["native"] or (
                run["methods"]["paragraph_coverage"] !=
                self.cfg["optional_methods"]["paragraph_coverage"]
            ):
                raise ValueError("Inconsistent baseline or sampling options")

    def observation(self, row, base, trace):
        path = self.root / row["image"]
        self.inputs[str(path)] = digest(path)
        with Image.open(path) as f:
            image = f.convert("RGB")
        pixels = sha256(image.tobytes()).hexdigest()
        if row.get("pixel_sha256", pixels) != pixels:
            raise ValueError("Changed pixels")
        info = paragraph_coverage.survey(image)
        if info != trace.get("survey", {}):
            raise ValueError("Different original geometry")
        if not retry.signal(info, base):
            return dict(survey=info, reason=None)
        identity = dict(
            protocol=self.protocol, pixels=pixels, size=list(image.size),
            baseline=base["pred"], at_limit=base["at_limit"],
        )
        key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        dest = self.args.cache / self.model / (key + ".json")
        if not dest.exists():
            if self.args.cached:
                raise FileNotFoundError(dest)
            if self.net is None:
                self.net = benchmark.Decoder(self.cfg, self.protocol["model"], self.args.device)
                model = self.net.adapter.model
                if model.training or any(p.requires_grad for p in model.parameters()):
                    raise ValueError("Frozen evaluation only")
            limit = self.cfg["runtime"]["max_new_tokens"]["text"]
            log = retry.observe(
                self.net.adapter, self.net.decode, image, base, limit, **self.options, controls=True
            )
            save(dest, dict(identity=identity, data=log))
        data = read(dest)
        self.inputs[str(dest)] = digest(dest)
        log = data["data"]
        if data["identity"] != identity or info != log["survey"] or (
            not log.get("full") or len(log.get("strips", ())) != len(info["peaks"])
        ):
            raise ValueError("Invalid observation")
        return log


def compare(probe, rows, systems, pair):
    pool = defaultdict(dict)
    counts = Counter(dict(drift=0, full_repeated=0, audit_reads=0))
    primary = retry.METHOD
    for row in rows:
        k = row["sample_id"]
        base = systems["baseline"][k]
        old = systems["paragraph_coverage"][k]
        if k in pool["baseline"]:
            raise ValueError("Repeated paragraph")
        if paragraph_coverage.controls(base, old)[0]["paragraph_coverage"] != old["pred"]:
            raise ValueError("Previous coverage is not reproducible")
        log = probe.observation(row, base, old)
        counts["audit_reads"] += int("full" in log) + len(log.get("strips", []))
        if "full" in log and old.get("views"):
            counts["full_repeated"] += 1
            counts["drift"] += int(log["full"] != old["views"]["full"])
        changes, stats = retry.choose(base, log)
        counts.update(stats)
        earlier, _ = paragraph_prefix.choose(base, old, systems["document_evidence"][k])
        pool["baseline"][k] = base
        pool["paragraph_coverage"][k] = old
        pool[paragraph_prefix.SINGLE][k] = dict(pred=earlier[paragraph_prefix.SINGLE])
        for name, text in changes.items():
            pool[name][k] = dict(pred=text)
    contrasts = [("baseline", m, m != "baseline") for m in pool]
    contrasts += [(m, primary, True) for m in pool if m not in ("baseline", primary)]
    for record in measure(rows, pool, pair, contrasts):
        method = pool[record["method"]]
        errors = sum(
            distance(letters(r["gt"]), letters(method[r["sample_id"]]["pred"])) for r in rows
        )
        retained = sum(
            systems["baseline"][k]["at_limit"]
            and method[k]["pred"] == systems["baseline"][k]["pred"] for k in method
        )
        yield dict(
            **record, **counts, content_edits=errors, capped_retained=retained,
            **coverage_counts(rows, method)
        )


def run(args, cfg, inputs):
    if any(len(x) != len(set(x)) for x in (args.models, args.cohorts)):
        raise ValueError("Duplicate model or cohort")
    pair = upstream_pairs(args.upstream_root)
    shared = {}
    for model in args.models:
        probe = Probe(args, cfg, model, inputs)
        for cohort in args.cohorts:
            suites = SETS[cohort]
            probe.check(suites)
            rows, outputs = matrix_data(args.matrix, model, suites, probe.root, inputs)
            if shared.setdefault(cohort, rows) != rows:
                raise ValueError("Mismatched inputs")
            groups = defaultdict(list)
            for row in archive_groups(rows) if cohort == "archive" else rows:
                dataset = DATASETS.get(row["source"])
                if dataset in (OMNI, REAL) and row["task"] == "text":
                    groups[dataset].append(row)
            if not groups:
                raise ValueError("No eligible paragraphs")
            for dataset, cases in groups.items():
                records = list(compare(probe, cases, outputs, pair))
                print(model, cohort, dataset, len(cases), records[0]["audit_reads"], flush=True)
                for record in records:
                    yield dict(cohort=cohort, model=model, **record)
        del probe
        gc.collect()
        if not args.cached and args.device.startswith("cuda"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("runs/evidence/paragraph-rows"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cohorts", choices=COHORTS, nargs="+", required=True)
    parser.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    parser.add_argument("--upstream-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cached", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    inputs = {str(p): digest(p) for p in (__file__, args.config)}
    print(write_table(run(args, cfg, inputs), args.output), "comparisons")
    save(args.output.with_suffix(".inputs.json"), dict(
        inputs=inputs, revisions=REVISIONS, output=digest(args.output),
    ))

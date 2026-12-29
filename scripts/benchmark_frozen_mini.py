#!/usr/bin/env python3
"""Run the revised crop reader directly on the original frozen 375-case mini."""

from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
import gc
from hashlib import sha256
import json
from pathlib import Path

import torch

from run_hncd_config import load_config
from score_scope_review import scope
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.experiments.frozen_inference import FrozenReader
from ocr_mech.interventions import revised_review
from ocr_mech.metrics.dataset_scores import DATASETS, OMNI, REAL, matrix_pair
from ocr_mech.metrics.evidence import measure
from ocr_mech.metrics.mini_cases import LOCAL
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.report.evidence_tables import MODELS, write_table


ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "configs/datasets/word_regions.lock.json"
MANIFEST = "mini_suite/mini_paddle_lock.jsonl"
REQUESTS = dict(line=90, paragraph=216, formula=20, table=49)


@dataclass(frozen=True)
class Request:
    index: int
    key: str
    path: Path
    kind: str


def roster(root, inputs):
    source = root / MANIFEST
    if digest(source) != read(LOCK)["inputs"][MANIFEST]:
        raise ValueError("Different mini manifest")
    inputs[str(source)] = digest(source)
    rows = read_rows(source)
    cases = [Request(i, r["sample_id"], root / r["image"], scope(r["task"], r["granularity"]))
             for i, r in enumerate(rows)]
    if len({c.key for c in cases}) != len(rows) or Counter(c.kind for c in cases) != REQUESTS:
        raise ValueError("Incomplete or repeated mini inputs")
    return rows, cases


def fingerprint(item):
    return sha256(json.dumps(item, sort_keys=True, allow_nan=False).encode()).hexdigest()


def protocol(cfg, model, device):
    weights = {}
    spec = cfg["models"][model]
    for key in ("path", "adapter"):
        if key in spec:
            for path in Path(spec[key]).glob("*.safetensors"):
                stat = path.stat()
                weights[str(path.resolve())] = [stat.st_size, stat.st_mtime_ns]
    if not weights:
        raise ValueError("The direct check needs local model weights")
    pkg = ROOT / "src/ocr_mech"
    files = [Path(__file__).resolve(), LOCK]
    for name in ["adapters", "experiments", "interventions", "tracing", "data"]:
        files.extend((pkg / name).rglob("*.py"))
    code = {str(path.relative_to(ROOT)): digest(path) for path in files}
    return dict(model=spec, weights=weights, device=device, config=fingerprint(cfg), code=code,
                manifest=read(LOCK)["inputs"][MANIFEST], seed=cfg["seed"], torch=str(torch.__version__))


@torch.inference_mode()
def predict(args, cfg, model, cases, inputs):
    """Only paths and the requested scope reach the reader. No historical predictions."""
    stamp = protocol(cfg, model, args.device)
    stamp_id = fingerprint(stamp)
    folder = args.output / model
    setting = folder / "settings.json"
    if not setting.exists() and not args.cached:
        save(setting, stamp)
    if read(setting) != stamp:
        raise ValueError(f"Different frozen model settings in {folder}")
    inputs[str(setting)] = digest(setting)
    data, lines = {}, {}
    for kind, request in [("line", "baseline"), *((s, "revised") for s in REQUESTS)]:
        reader = None
        batch = [case for case in cases if case.kind == kind]
        for i, case in enumerate(batch, 1):
            method = revised_review.resolve(kind, request)
            file = folder / request / f"{case.index:03d}.json"
            img = inputs[str(case.path)] = digest(case.path)
            identity = dict(settings=stamp_id, image=img, scope=kind, key=case.key, request=request)
            if not file.exists() and not args.cached:
                if reader is None:
                    reader = FrozenReader(deepcopy(cfg), model, kind, request, args.device)
                result = reader.read(case.path)
                save(file, dict(identity=identity, result=result, digest=fingerprint(result)))
            entry = read(file)
            item = entry["result"]
            if entry["identity"] != identity or entry["digest"] != fingerprint(item):
                raise ValueError(f"Changed image or prediction for {case.key}")
            if (item["model"], item["scope"], item["requested"], item["method"]) != (
                model, kind, request, method
            ):
                raise ValueError("Unexpected reader or method")
            if not isinstance(item["pred"], str):
                raise ValueError("Missing prediction")
            inputs[str(file)] = digest(file)
            if request == "baseline":
                lines[case.key] = item["pred"]
            else:
                original = lines[case.key] if kind == "line" else item["original"]
                if item.get("original", original) != original or not isinstance(original, str):
                    raise ValueError("Mismatched native reading")
                data[case.key] = dict(original=original, pred=item["pred"], pp6=item["pp6_forwards"])
            if i % 20 == 0 or i == len(batch):
                print(model, kind, request, i, "of", len(batch), flush=True)
        if reader is not None:
            del reader
            gc.collect()
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()
    if len(data) != len(cases):
        raise ValueError("Missing direct predictions")
    return data


def archived(root, cfg, model, rows, inputs):
    """Optional post-hoc audit. Neither confusion counts nor text may override direct reads."""
    from probe_block_check import BlockProbe
    from score_dataset_metrics import matrix_data
    from score_scope_review import line_data
    from ocr_mech.interventions import scope_review

    args = Namespace(matrix=root / "legacy", lines=root / "history", bench=Path(cfg["bench_root"]),
                     cache=root / "paragraph-rows", words=root / "block-words",
                     device="cuda:0", cached=True)
    cases, methods = matrix_data(args.matrix, model, ["mini"], args.bench, inputs)
    if cases != rows:
        raise ValueError("The matrix used a different mini")
    probe = BlockProbe(args, cfg, model, inputs)
    probe.check(["mini"])
    raw = methods["baseline"]
    subset = [r for r in rows if r["granularity"] == "line"]
    lines = line_data(args, model, ["mini"], subset, raw, inputs)
    history = {}
    for row in rows:
        k = row["sample_id"]
        kind = scope(row["task"], row["granularity"])
        parent, alternate = raw[k], methods["document_evidence"][k]
        if kind == "line":
            chosen = lines["grid_fields"][k]["pred"]
        elif kind == "paragraph":
            chosen = probe.process(row, methods)[0]["block_check"]
        elif kind == "formula":
            chosen = scope_review.formula(parent, alternate)
        else:
            chosen = scope_review.preserve_table(parent, alternate)[0]
        history[k] = dict(original=parent["pred"], pred=chosen)
    return history


def summaries(rows, data, upstream, history=None):
    pool = {"baseline": {}, "revised": {}}
    groups = defaultdict(list)
    for row in rows:
        key = row["sample_id"]
        ds = (DATASETS | LOCAL)[row["source"]]
        kind = scope(row["task"], row["granularity"])
        groups[ds, kind].append(row)
        pool["baseline"][key] = dict(pred=data[key]["original"])
        pool["revised"][key] = dict(pred=data[key]["pred"])
    ids = pool["baseline"].keys()
    if len(ids) != len(rows) or ids != data.keys() or (history is not None and ids != history.keys()):
        raise ValueError("Incomplete or duplicated predictions")
    for (dataset, kind), cases in groups.items():
        keys = [r["sample_id"] for r in cases]
        audit = {name + "_drift": (
            sum(history[k][name] != data[k][name] for k in keys) if history is not None else ""
        ) for name in ["original", "pred"]}
        scorer = upstream if dataset in (OMNI, REAL) else matrix_pair
        protocol = {OMNI: "v16", REAL: "v15"}.get(
            dataset, "local_crop" if dataset in LOCAL.values() else "dataset"
        )
        for result in measure(cases, pool, scorer, [
            ("baseline", "baseline", True), ("baseline", "revised", True)
        ]):
            yield dict(cohort="mini", scope=kind, protocol=protocol,
                       pp6_forwards=sum(data[k]["pp6"] for k in keys), **audit, **result)


def run(args):
    cfg = load_config(args.config)
    if len(set(args.models)) != len(args.models):
        raise ValueError("Repeated model")
    inputs = {str(args.config): digest(args.config)}
    rows, cases = roster(Path(cfg["bench_root"]), inputs)
    upstream = upstream_pairs(args.upstream_root)
    torch.manual_seed(cfg["seed"])
    if not args.cached and args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    # No matrix or reference-assisted scoring until the complete set of models is done.
    direct = {model: predict(args, cfg, model, cases, inputs) for model in args.models}
    results = []
    for model in args.models:
        historical = None
        if args.audit_root:
            historical = archived(args.audit_root, cfg, model, rows, inputs)
        summary = list(summaries(rows, direct[model], upstream, historical))
        if len(summary) != 20 or sum(int(r["n"]) for r in summary) != 750:
            raise ValueError("Expected all ten source and task strata")
        results.extend(dict(model=model, **r) for r in summary)
    name = "audit" if args.audit_root else "scores"
    dest = args.output / (name + ".csv")
    print(write_table(results, dest), "mini results")
    save(dest.with_suffix(".inputs.json"), dict(inputs=inputs, revisions=REVISIONS, output=digest(dest)))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--upstream-root", type=Path, required=True)
    cli.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--cached", action="store_true")
    cli.add_argument("--audit-root", type=Path, help="Optional historical matrix for text drift checks")
    run(cli.parse_args())

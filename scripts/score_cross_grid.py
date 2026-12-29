#!/usr/bin/env python3
"""Score fixed geometry decisions against the existing grid reader, one source at a time."""

from argparse import ArgumentParser, Namespace
from pathlib import Path

from PIL import Image

import probe_cross_grid as probe
import probe_grid_auxiliary as auxiliary
from review_line_fields import load_review
from run_hncd_config import load_config
from score_dataset_metrics import matrix_data
from score_grid_auxiliary import predictions, verify_image
from ocr_mech.config import digest, read, save
from ocr_mech.data.server import read_rows
from ocr_mech.data.single_reader import pixel_hash
from ocr_mech.metrics import border_ink, reader_contrast
from ocr_mech.report.evidence_tables import MODELS, write_table


def load_pairs(root, cfg, inputs):
    directory = root / "cross-grid"
    plan_file = directory / "plan.json"
    meta_file = directory / "inputs.json"
    meta, plan = read(meta_file), read(plan_file)
    inputs[str(meta_file)] = digest(meta_file)
    files = {str(plan_file): digest(plan_file)}
    if meta["device"] != "cuda:0" or plan["driver"] != digest(probe.__file__):
        raise ValueError("Unexpected decision driver or device")
    pairs = {}
    for model in ("pp6", *MODELS):
        settings = probe.signature(cfg, model, meta["device"], plan_file)
        for case in plan["cases"]:
            if not case["different"] or (case["cohort"] == "double" and model == "pp6"):
                continue
            file = directory / case["suite"] / model / f"{case['index']:04d}.json"
            key = (model, case["suite"], case["index"])
            records = probe.recorded(file, case, settings)
            if key in pairs or set(records) != {"original", "masked"}:
                raise ValueError("Missing or repeated re-read")
            pairs[key] = records
            files[str(file)] = digest(file)
    if files != meta["inputs"]:
        raise ValueError("Different replay files")
    inputs.update(files)
    return plan, pairs


def panel(root, name, plan, info, inputs):
    folder, suites, expected = probe.PANELS[name]
    rows, cases, pp = [], {}, {}
    for suite in suites:
        file = root / folder / suite / "manifest.jsonl"
        inputs[str(file)] = digest(file)
        if inputs[str(file)] != plan["manifests"][suite]:
            raise ValueError("Changed cohort manifest")
        batch = read_rows(file)
        if name == "double":
            lock = Path(__file__).resolve().parents[1] / "configs/datasets/double_rows.lock.json"
            inputs[str(lock)] = digest(lock)
            if read(lock)[suite]["sha256"] != inputs[str(file)]:
                raise ValueError("Double-row labels changed")
        items = [c for c in plan["cases"] if c["suite"] == suite]
        for i, (row, case) in enumerate(zip(batch, items, strict=True)):
            k = row["sample_id"]
            if (k in cases or (name, k, i, row["image"]) !=
                    (case["cohort"], case["key"], case["index"], case["path"])):
                raise ValueError("Inconsistent plan order or duplicate")
            flags = case["masks"]
            if (set(flags) != set(probe.RULES) or any(type(v) is not bool for v in flags.values())
                    or case["different"] != (len(set(flags.values())) > 1)):
                raise ValueError("Invalid selection")
            rows.append(row)
            cases[k] = case
        if name != "double":
            path = root / "aux-grid" / (suite + ".json")
            setup = dict(info["settings"], suite=suite, manifest=inputs[str(file)])
            pp.update(auxiliary.cached(path, setup, batch, inputs))
            if info["inputs"][str(path)] != inputs[str(path)]:
                raise ValueError("PP6 control changed")
    if len(rows) != expected:
        raise ValueError(f"Unexpected count for {name}")
    return rows, cases, pp


def vlm_reference(root, cfg, name, model, rows, cases, pp, inputs):
    """Preserve the original VLM read and the corresponding review under grid."""
    folder, suites, _ = probe.PANELS[name]
    matrix = root / ("transfer-fresh" if folder == "transfer" else folder)
    bench = Path(cfg["bench_root"])
    actual, systems = matrix_data(matrix, model, suites, bench, inputs)
    if actual != rows:
        raise ValueError("VLM inputs differ from the plan")
    double = name == "double"
    reviews = None if double or set(reader_contrast.DIRECT) <= systems.keys() else {}
    required = ["grid_line"] if double else (
        ["grid_line", "grid_fields"] if reviews is None
        else ["line_prefilter", "filtered_fields", "evidence_lines"]
    )
    for suite in suites:
        path = matrix / suite / model
        run = read(path / "run.json")
        if ((run["model"], run["seed"], run["runtime"]) !=
                (cfg["models"][model], cfg["seed"], cfg["runtime"])
                or any(run["methods"][t] != cfg["optional_methods"][t] for t in required)):
            raise ValueError("Different VLM settings")
        if reviews is not None:
            fields = load_review(path, "evidence_lines", inputs, "cuda")
            if not fields:
                raise ValueError(f"First run GPU field review for {path}")
            reviews.update(fields)
    previous = {}
    for row in rows:
        k = row["sample_id"]
        case = cases[k]
        mask = case["masks"]["grid"]
        if double:
            line = systems["grid_line"][k]
        else:
            veto = reviews is not None and systems["line_prefilter"][k]["masked_input"] and not mask
            _, line, joint = predictions(row, systems, reviews, veto)
            if joint["masked_input"] != mask:
                raise ValueError("Joint reader used another region")
        if line["masked_input"] != mask:
            raise ValueError("Inconsistent original selection")
        with Image.open(bench / row["image"]) as fp:
            im = fp.convert("RGB")
            if pixel_hash(im) != case["pixels"]:
                raise ValueError("Changed original pixels")
            if not double:
                verify_image(im, line, pp[k])
        previous[k] = dict(pred=line["pred"], ids=line["token_ids"], at_limit=line["at_limit"])
        if not double:
            previous[k].update(fields=joint["pred"], line_read=joint.get("line_read"))
            if "at_limit" in joint:
                previous[k]["fields_at_limit"] = joint["at_limit"]
    return previous


def select(ids, cases, pairs, model, original, rule):
    """Use a new prediction only if the chosen image changes. Count drift on the repeated arm."""
    selected, repeated = {}, {}
    delta = dict(reread=0, unmasked=0, masked=0)
    for k in ids:
        case, old = cases[k], original[k]
        a, b = case["masks"]["grid"], case["masks"][rule]
        selected[k] = repeated[k] = old
        if not case["different"]:
            if a != b:
                raise ValueError("Changed decision missing its pair")
            continue
        record = pairs[model, case["suite"], case["index"]]
        current = record["masked" if a else "original"]
        delta["reread"] += 1
        for key in old:
            col = "drift_" + key
            delta[col] = delta.get(col, 0) + (old[key] != current[key])
        if a != b:
            delta["masked" if b else "unmasked"] += 1
            repeated[k] = current
            selected[k] = record["masked" if b else "original"]
    return selected, repeated, delta


def stratum(row, cases, double):
    """No pooling across different requested outputs or amounts of second-line ink."""
    if not double:
        return row["source"]
    suite = cases[row["sample_id"]]["suite"]
    meta = row["meta"]
    expected = meta["first"] + ("\n" + meta["second"] if meta["complete"] else "")
    if row["gt"] != expected:
        raise ValueError("Inconsistent requested lines")
    return suite, row["tier"], 2 if meta["complete"] else 1


def evaluate(rows, cases, pairs, model, original, *, double=False):
    groups = {stratum(r, cases, double) for r in rows}
    if len(groups) != 1:
        raise ValueError("Score each requested extent and tier separately")
    ids = [r["sample_id"] for r in rows]
    for rule in probe.RULES[1:]:
        selected, repeated, counts = select(ids, cases, pairs, model, original, rule)
        base = dict(rule=rule, model=model, **counts)
        if double:
            dataset, level, requested = next(iter(groups))
            outputs = dict(baseline={k: original[k] for k in ids}, candidate=selected, repeated=repeated)
            old, new, fresh = border_ink.compare_lines(rows, outputs)
            yield dict(
                **base, reader="single", dataset=dataset, level=level, requested_lines=requested,
                metric="content_cer", first_before=old["first"], first_after=new["first"],
                second_before=old["second"], second_after=new["second"],
                n=new["n"], chars=new["chars"], groups=new["groups"], count_before=old["edits"],
                count_after=new["edits"], before=old["edits"] / old["chars"],
                after=new["edits"] / new["chars"], saved=new["net_edits_saved"],
                paired_saved=fresh["edits"] - new["edits"], gain=-new["delta"],
                ci_low=-new["ci_high"], ci_high=-new["ci_low"], changed=new["changed"],
                both_before=old["both"], both_after=new["both"], lost_both=new["lost_both"],
                lost_one=new["lost_one"], regained_both=new["regained_both"],
                wins=new["wins"], losses=new["losses"],
            )
            continue
        for key in (["pred"] if model == "pp6" else ["pred", "fields"]):
            before, after, recheck = [{k: table[k][key] for k in ids}
                                      for table in (original, selected, repeated)]
            stats = reader_contrast.outcomes(rows, [before, after])
            stats.pop("probability")
            paired = stats if recheck == before else reader_contrast.outcomes(rows, [recheck, after])
            yield dict(**base, reader="joint" if key == "fields" else "single",
                       **stats, paired_saved=paired["saved"])


def score(args, cfg, inputs):
    plan, pairs = load_pairs(args.root, cfg, inputs)
    suites = [s for _, group, _ in probe.PANELS.values() for s in group]
    if (len(suites) != len(set(suites)) or set(suites) != plan["manifests"].keys()
            or {c["suite"] for c in plan["cases"]} != set(suites)):
        raise ValueError("Missing or repeated suites")
    path = args.root / "aux-grid" / "inputs.json"
    inputs[str(path)] = digest(path)
    info = read(path)
    if info["settings"] != auxiliary.protocol(Namespace(config=args.config, device="cuda:0")):
        raise ValueError("Unexpected PP6 control settings")
    for name in probe.PANELS:
        rows, cases, pp = panel(args.root, name, plan, info, inputs)
        double = name == "double"
        models = MODELS if double else ("pp6", *MODELS)
        partition = {r["sample_id"]: stratum(r, cases, double) for r in rows}
        batches = sorted(set(partition.values()))
        for model in models:
            if model == "pp6":
                previous = {k: dict(pred=item["pred"]) for k, item in pp.items()}
            else:
                previous = vlm_reference(args.root, cfg, name, model, rows, cases, pp, inputs)
            for value in batches:
                sub = [r for r in rows if partition[r["sample_id"]] == value]
                for record in evaluate(sub, cases, pairs, model, previous, double=double):
                    yield dict(cohort=name, **record)
        print(name, len(rows), "complete", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    files = [__file__, args.config, auxiliary.__file__, probe.__file__,
             reader_contrast.__file__, border_ink.__file__]
    inputs = {str(p): digest(p) for p in files}
    print(write_table(score(args, cfg, inputs), args.output), "comparisons")
    save(args.output.with_suffix(".inputs.json"), dict(inputs=inputs, output=digest(args.output)))

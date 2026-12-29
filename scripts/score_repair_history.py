#!/usr/bin/env python3
"""Re-score the fixed paragraph reader on all previously verified source panels."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

from audit_checked_mini import adjusted
from audit_matched_letters import checked_input
import benchmark_ocr_repair as repair
from run_hncd_config import load_config
from score_distributed import manifests
from ocr_mech.config import digest, read, save
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.report.checked_table import close, index, key
from ocr_mech.report.evidence_tables import MODELS, read_csv, write_table


def matching_sources(args, model, prior, check, keys):
    before = read(prior(args.root/"checked"/model/"blocks.json"))
    after = read(check(args.root/"word-fit"/"history"/(model+".json")))
    if before.keys() != keys or after.keys() != keys:
        raise ValueError("Different image selections")
    outputs = {}
    for k, value in after.items():
        texts = before[k]["texts"]
        item = dict(original=texts["baseline"], spaced=texts["checked"], pp6=0)
        for name, base, label in (("single", "original", "baseline"), ("combined", "checked", "checked")):
            if value[base]["source"] != texts[label]:
                raise ValueError("Changed historical starting text")
            item[name] = value[base]["results"]["word_fit"]["pred"]
        outputs[k] = item
    return outputs


def panels(args, check, cfg):
    guide = read(check(args.root/"checked"/"plan.json"))
    if len(guide["images"]) != 876:
        raise ValueError("Incomplete paragraph history")
    sets = {}
    root = Path(cfg["bench_root"])
    for part, ids in guide["panels"].items():
        groups = defaultdict(list)
        for r in manifests(args.root, root, part, check):
            k = ids[r["sample_id"]]
            if k != digest(check(root/r["image"])):
                raise ValueError("Unmatched paragraph")
            groups[r["source"], "paragraph"].append(r)
        names = [r["sample_id"] for rows in groups.values() for r in rows]
        if len(names) != len(ids) or set(names) != set(ids):
            raise ValueError("Incomplete paragraph batch")
        sets[part] = groups
    if len(sets) != 10 or sum(map(len, sets.values())) != 19:
        raise ValueError("Wrong number of panels")
    return guide, sets


def run(args):
    cfg = load_config(args.config)
    pairs = upstream_pairs(args.upstream_root)
    files = {str(f): digest(f) for f in (args.config, __file__, repair.__file__, repair.bench.__file__,
                                         repair.bench.scoring.__file__)}
    folder = args.root/"checked"
    previous = folder/"summary.inputs.json"
    proof = args.root/"word-fit"/"history.inputs.json"
    history = folder/"scores.csv"
    for path in (previous, proof):
        if read(path)["revisions"] != REVISIONS:
            raise ValueError("Changed evaluation versions")
    if read(previous)["outputs"]["scores"] != digest(history):
        raise ValueError("Unexpected earlier score table")
    files[str(history)] = digest(history)
    scores = index((r for r in read_csv([history]) if r["reference"] == "baseline"
                    and r["method"] in ("baseline", "checked")), lambda r: (key(r), r["method"]))
    check, prior = checked_input(proof, files), checked_input(previous, files)
    check(args.config)
    guide, batches = panels(args, check, cfg)
    output = {"single": [], "combined": []}
    for model in MODELS:
        readings = matching_sources(args, model, prior, check, guide["images"].keys())
        for part, groups in batches.items():
            inputs = guide["panels"][part]
            for mode, entries in output.items():
                data = {k: dict(readings[s], pred=readings[s][mode]) for k, s in inputs.items()}
                for result in repair.score(groups, data, model, pairs, mode):
                    protocol = {"OmniDocBench": "v16", "Real5-OmniDocBench": "v15"}
                    result.update(cohort=part, protocol=protocol.get(result["dataset"], "local_crop"))
                    result["pp6_forwards"] = 0 if mode == "single" else ""
                    for name in ("baseline", "checked"):
                        ref = scores[key(result), name]
                        if (result["metric"] != ref["metric"] or not close(result[name], ref[ref["metric"]])
                                or any(int(ref[k]) != result[k] for k in ("n", "groups"))):
                            raise ValueError("Unmatched original scores or groups")
                    entries.append(result)
        print(model, len(readings), len(output["single"]), flush=True)
    if len(scores) != 114:
        raise ValueError("Incomplete historical references")
    stamps = {}
    for mode, items in output.items():
        path = args.output/(mode+".csv")
        print(write_table(list(adjusted(items, 57)), path), path)
        stamps[mode] = digest(path)
    save(args.output/"inputs.json", dict(inputs=files, outputs=stamps, revisions=REVISIONS))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/repair-history"))
    run(cli.parse_args())

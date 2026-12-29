#!/usr/bin/env python3
"""Recheck punctuation drift and a separate grid repair on all previously scored tables."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

from PIL import Image

import audit_table_width as prior
import read_table_markers as reader
from run_hncd_config import load_config
from ocr_mech.config import digest, save
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.report.evidence_tables import MODELS, write_table


def roster(args, model, data, inputs):
    for name, rows, results in prior.replay(args.root, data, model, inputs):
        if name == "natural":
            continue
        if name == "lock":
            current, texts = prior.from_direct(args, data, model, "lock", inputs)
            if rows != current or results != texts:
                raise ValueError("Replay differs from direct reads")
        yield name, rows, results
    yield "dev", *prior.from_direct(args, data, model, "dev", inputs)


def observations(name, model, rows, systems, data, inputs, changes):
    groups = defaultdict(list)
    values = defaultdict(dict)
    valid = {"baseline", "checked"}
    if set(systems) != valid:
        raise ValueError("Unexpected transcript set")
    for i, r in enumerate(rows):
        k = r["sample_id"]
        path = data/r["image"]
        groups[r["source"]].append(r)
        inputs[str(path)] = digest(path)
        raw, reviewed = [systems[t][k] for t in ("baseline", "checked")]
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            note = reader.evaluate(rgb, raw, reviewed)
            lines = reader.width_check.check(rgb, reviewed)["pred"]
        texts = dict(checked=reviewed, lines=lines, **note["predictions"])
        values[k] = dict(baseline=raw, **texts)
        for v in note["markers"]:
            errors = v["evidence"]
            changes.append(dict(cohort=name, model=model, index=i, source=r["source"],
                                old=f"U+{ord(v['old']):04X}", new=f"U+{ord(v['new']):04X}",
                                cells=len(v["cells"]), characters=v["count"], width=v["width"],
                                measured=len(errors), em_total=sum(t for _, _, t, _, _ in errors),
                                before_error=sum(a for _, _, _, a, _ in errors),
                                after_error=sum(b for _, _, _, _, b in errors),
                                retained=reader.reverse(v, "stable")))
    return groups, values


def run(args):
    cfg = load_config(args.config)
    data = Path(cfg["bench_root"])
    files = (args.config, __file__, reader.__file__, reader.width_check.__file__, reader.tr.__file__, prior.__file__)
    inputs = {str(p): digest(p) for p in files}
    pair = upstream_pairs(args.upstream)
    scores, changes = [], []
    for model in MODELS:
        distinct = set()
        for name, rows, systems in roster(args, model, data, inputs):
            groups, values = observations(name, model, rows, systems, data, inputs, changes)
            distinct.update(inputs[str(data/r["image"])] for r in rows)
            for source, samples in groups.items():
                def texts(method):
                    return {r["sample_id"]: values[r["sample_id"]][method] for r in samples}

                for reference in ("baseline", "checked"):
                    for policy in ("checked", "lines", *reader.POLICIES):
                        if reference == policy:
                            continue
                        change = prior.score(samples, texts(reference), texts(policy), pair)
                        if reference == "checked" and policy not in ("lines", "combined"):
                            if change["before_structure"] != change["structure"]:
                                raise ValueError("Markers affected the structural score")
                        scores.append(dict(cohort=name, model=model, source=source, reference=reference,
                                           method=policy, **change))
            path = args.output/name/(model+".json")
            save(path, values)
            inputs[str(path)] = digest(path)
        print(model, len(distinct), "distinct files", flush=True)
    outputs = {}
    for key, items in (("scores", scores), ("changes", changes)):
        path = args.output/(key+".csv")
        print(write_table(items, path), path)
        outputs[key] = digest(path)
    save(args.output/"inputs.json", dict(inputs=inputs, outputs=outputs, revisions=REVISIONS))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--root", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--upstream", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    parser.add_argument("--output", type=Path, default=Path("runs/evidence/table-markers"))
    run(parser.parse_args())

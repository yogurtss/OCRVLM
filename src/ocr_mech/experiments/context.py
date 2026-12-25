"""Balanced context experiment. Save raw predictions before scoring."""

import argparse
import hashlib
import json
from itertools import chain
import re
from pathlib import Path

import torch

from ..data.context_pairs import quartets, formula_stress
from ..interventions.context import diagnose, rerank_table, rerank_formula, divergence


def match_lengths(rows, include_target=False):
    """Group a flat digit using redundant braces in earlier terms only."""
    out = []
    for r in rows:
        prefix, last = r["gt"].rsplit("+", 1)
        prefix = re.sub(r"_\{i(\d)\}", lambda m: "_{i{" + m.group(1) + "}}", prefix)
        if include_target:
            last = re.sub(r"_\{i(\d)\}", lambda m: "_{i{" + m.group(1) + "}}", last)
        out.append(dict(r, gt=prefix + "+" + last))
    return out


@torch.inference_mode()
def run(args):
    from ..adapters.context_paddle import ContextPaddle

    path = Path(args.model)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    with (path / "model.safetensors").open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    meta = dict(model=str(path), sha256=sha, seed=20261225, torch=torch.__version__)
    torch.manual_seed(meta["seed"])
    model = ContextPaddle(path)
    for stage in (
        ["behavior", "routes", "rollout", "matched", "aligned"]
        if args.stage == "all"
        else [args.stage]
    ):
        run_stage(model, output, stage, meta)


def run_stage(model, output, stage, meta):
    sha = meta["sha256"]
    dest = output / f"{stage}.jsonl"
    done = set()
    if stage == "rollout":
        baseline = {}
        for g in map(json.loads, (output / "behavior.jsonl").read_text().splitlines()):
            if g["sha256"] != sha:
                raise ValueError("Rollout needs predictions from the same checkpoint")
            baseline[g["group"]] = g["values"]
    if dest.exists():
        for line in dest.read_text().splitlines():
            row = json.loads(line)
            if row["sha256"] != sha:
                raise ValueError("Different model in output directory")
            done.add(row["group"])
    (output / f"{stage}.json").write_text(json.dumps(meta, indent=2))
    with dest.open("a") as stream:
        for index, (rows, images) in enumerate(chain(quartets(), formula_stress())):
            first = rows[0]
            if first["group"] in done:
                continue
            if stage in ("matched", "aligned"):
                if first["kind"] != "nested":
                    continue
                rows = match_lengths(rows, stage == "aligned")
                ids = [model.encode(r["gt"]) for r in rows]
                i = divergence(ids[0], ids[1])
                j = divergence(ids[2], ids[3])
                assert (
                    i == j
                    and sum(a != b for a, b in zip(ids[0][:i], ids[2][:j])) == first["repeat"]
                )
            if stage == "rollout":
                if first["task"] not in ("table", "formula"):
                    continue
                values = []
                for im, pred in zip(images, baseline[first["group"]], strict=True):
                    if first["task"] == "formula":
                        out, action = rerank_formula(
                            model, model.prepare([im], "formula"), pred["pred"]
                        )
                    else:
                        out, action = rerank_table(model, model.prepare([im], "table"), pred["ids"])
                    values.append(dict(action=action, pred=pred["pred"] if out is None else out))
            else:
                batch = model.prepare(images, first["task"])
            if stage == "behavior":
                values = list(model.greedy(batch))
            elif stage in ("probe", "routes", "matched", "aligned"):
                values = diagnose(model, batch, rows, route=stage in ("routes", "matched"))

            print(
                json.dumps(
                    dict(group=first["group"], sha256=sha, rows=rows, values=values),
                    ensure_ascii=False,
                ),
                file=stream,
                flush=True,
            )
            if index % 10 == 0:
                print(stage, index, first["group"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--stage",
        choices=["behavior", "probe", "routes", "rollout", "matched", "aligned", "all"],
        default="all",
    )
    run(parser.parse_args())

#!/usr/bin/env python3
"""Time complete frozen reads with and without selective verification of printed words."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import string
import time

from PIL import Image
import torch

from probe_printed_blocks import rows_for
from profile_frozen import sample
from run_hncd_config import load_config
from score_dataset_metrics import matrix_data
from ocr_mech.config import digest, read, save
from ocr_mech.experiments import benchmark
from ocr_mech.experiments.matrix import plan
from ocr_mech.interventions import printed_agreement as agreement, printed_words
from ocr_mech.interventions.word_consensus import index, revise
from ocr_mech.metrics import printed_time
from ocr_mech.metrics.mini_cases import archive_groups
from ocr_mech.report.evidence_tables import MODELS, write_table


def every_word(ctx, reader, image, base, limit):
    """Same two visual checks per word. Delay picking likely disputes until after re-reading."""
    text = base["pred"]
    if base["at_limit"] or not index(text):
        return dict(pred=text, edits=[], checked=0)
    rows = list(printed_words.locate_words(reader, image))
    count = 0
    for line in rows:
        for word in line["words"]:
            views = printed_words.read_crop(reader, word["crop"], audit=False)
            word["agrees"] = word["line"] in {v.strip(string.punctuation) for v in views.values()}
            count += 1
    edits = []
    for matches in agreement.localize(text, rows):
        claims = [(word, m) for word, m in matches if word["agrees"]]
        if len(claims) == 1:
            word, m = claims[0]
            if m[0] != word["line"]:
                edits.append(dict(start=m.start(), end=m.end(), old=m[0],
                                  new=word["line"], box=word["box"]))
    if edits:
        result = revise(text, edits)
        ids = ctx.encode(result)
        if ids and len(ids) < limit and ctx.tok.decode(ids, skip_special_tokens=True) == result:
            return dict(pred=result, edits=edits, checked=count)
    return dict(pred=text, edits=[], checked=count)


def select(cfg, args, inputs):
    candidates = defaultdict(list)
    expected = {}
    bench = Path(cfg["bench_root"])
    for suite in ("mini", "virgin", "virgin_v2"):
        rows, systems = matrix_data(args.matrix, args.model, [suite], bench, inputs)
        path = args.matrix / suite / args.model / "run.json"
        run = read(path)
        if run["model"] != cfg["models"][args.model] or run["runtime"] != cfg["runtime"]:
            raise ValueError("Different model or decoding settings")
        locked = rows_for(cfg, suite)
        ids = {r["sample_id"] for r in locked}
        if [r for r in rows if r["sample_id"] in ids] != locked:
            raise ValueError("Different source images")
        for row in locked:
            candidates[row["source"]].append(row)
            key = row["sample_id"]
            expected[key] = {}
            for method in ("baseline", "printed_agreement"):
                if run["methods"][method] != cfg["methods"][method]:
                    raise ValueError(f"Different {method} options")
                result = systems[method][key]
                expected[key][method] = printed_time.fingerprint(result["pred"], result.get("edits", []))
    if sorted(map(len, candidates.values())) != [72, 92, 208] or len(expected) != 372:
        raise ValueError("Expected all printed blocks on the three manifests")
    items = [r for src in sorted(candidates) for r in sample(candidates[src], 16, cfg["seed"])]
    selected = sample(archive_groups(items), 48, cfg["seed"])
    for r in selected:
        p = bench / r["image"]
        inputs[str(p)] = digest(p)
    return selected, expected


@torch.inference_mode()
def run(cfg, args, rows):
    torch.manual_seed(cfg["seed"])
    gpu = args.device.startswith("cuda")
    if gpu:
        torch.cuda.set_device(args.device)
    net = benchmark.Decoder(cfg, cfg["models"][args.model], args.device)
    limit = cfg["runtime"]["max_new_tokens"]["text"]
    choices = printed_time.METHODS

    def timed(row, method, repeat):
        path = Path(cfg["bench_root"]) / row["image"]
        request = {k: row[k] for k in ("sample_id", "source", "task", "quadrant", "prompt")}
        if gpu:
            torch.cuda.synchronize()
        start = time.perf_counter()
        base = net.predict(path, request, "baseline", {})
        if method == "baseline":
            result = base
        elif method == "printed_agreement":
            result = net.predict(path, request, method, dict(baseline=base))
        else:
            with Image.open(path) as f:
                image = f.convert("RGB")
            result = every_word(net.context, net.line_ctc, image, base, limit)
        if gpu:
            torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        return dict(
            key=row["sample_id"], method=method, repeat=repeat, seconds=seconds,
            checked=result.get("checked", 0), base=printed_time.fingerprint(base["pred"], []),
            result=printed_time.fingerprint(result["pred"], result.get("edits", [])),
        )

    for method in choices:
        timed(rows[0], method, -1)
    for reader in (net.adapter, net.line_ctc):
        if reader.model.training or any(p.requires_grad for p in reader.model.parameters()):
            raise ValueError("Expected frozen inference")
    records = []
    for j in range(2):
        for i, r in enumerate(rows):
            first = (j + i) % len(choices)
            records.extend(timed(r, name, j) for name in choices[first:] + choices[:first])
            if (i + 1) % 8 == 0:
                print(args.model, j, i + 1, flush=True)
    return dict(
        gpu=torch.cuda.get_device_name() if gpu else args.device,
        pytorch=str(torch.__version__), measurements=records,
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--matrix", type=Path, default=Path("runs/evidence/legacy"))
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cached", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)
    plan(cfg, [args.model], ["printed_agreement"])
    paths = (__file__, args.config, benchmark.__file__, agreement.__file__,
             printed_words.__file__, printed_time.__file__)
    inputs = {str(f): digest(f) for f in paths}
    selected, expected = select(cfg, args, inputs)
    stamp = dict(model=args.model, device=args.device, inputs=inputs)
    path = args.output.with_suffix(".measurements.json")
    if not args.cached:
        save(path, dict(stamp=stamp, **run(cfg, args, selected)))
    data = read(path)
    if data["stamp"] != stamp:
        raise ValueError("Changed inputs to timing measurements")
    stats = printed_time.summarize(selected, data["measurements"], expected)
    scores = [dict(model=args.model, device=data["gpu"], pytorch=data["pytorch"], **r) for r in stats]
    print(write_table(scores, args.output), "printed timings")

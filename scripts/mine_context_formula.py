"""Exploratory natural formula audit, one complex crop per training-pool group, excluding evaluation documents."""

import argparse
import json
from pathlib import Path
import torch
from PIL import Image

from build_mini_suite import omni_doc_group, poly_to_bbox
from ocr_mech.adapters.context_paddle import ContextPaddle


def candidates(bench):
    raw = bench / "raw/OmniDocBench"
    banned = {
        r["group_id"]
        for f in bench.glob("*/*.jsonl")
        if "train_pool" not in f.stem
        for r in map(json.loads, f.open())
        if "group_id" in r
    }
    pool = {
        r["group_id"] for r in map(json.loads, (bench / "full_suite/full_train_pool.jsonl").open())
    }
    groups = {}
    for page in json.loads((raw / "OmniDocBench.json").read_text()):
        name = Path(page["page_info"]["image_path"]).name
        group = omni_doc_group(name)
        if group not in pool or group in banned or not (raw / "images" / name).is_file():
            continue
        for box in page["layout_dets"]:
            s = box.get("latex", "")
            if (
                box["category_type"] != "equation_isolated"
                or box.get("ignore")
                or not 35 < len(s) < 230
            ):
                continue
            score = s.count("_") + s.count("^") + s.count("frac")
            if score and (group not in groups or score > groups[group][0]):
                groups[group] = (score, name, box)
    if not groups:
        raise ValueError("No eligible formula images in local training pool")
    for group, (_, name, box) in groups.items():
        with Image.open(raw / "images" / name) as source:
            rect = poly_to_bbox(box["poly"], *source.size, pad=5)
            if rect is not None:
                yield (
                    dict(group=group, page=name, rect=rect, gt=box["latex"]),
                    source.crop(rect).convert("RGB"),
                )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    args = parser.parse_args()
    model = ContextPaddle(args.model)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "omni_formula.jsonl").open("w") as stream:
        for i, (row, img) in enumerate(candidates(args.bench)):
            img.save(args.output / f"formula_{i}.png")
            pred = next(model.greedy(model.prepare([img], "formula"), limit=256))
            print(
                json.dumps(dict(index=i, **row, **pred), ensure_ascii=False),
                file=stream,
                flush=True,
            )
    print("Completed", args.output)


if __name__ == "__main__":
    main()

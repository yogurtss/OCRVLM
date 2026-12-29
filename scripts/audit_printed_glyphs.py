#!/usr/bin/env python3
"""Measure glyph verification on all mini paragraphs and on balanced rendering controls."""

from argparse import ArgumentParser, Namespace
from collections import Counter
import csv
from math import isclose
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont
from transformers import AutoTokenizer

import benchmark_checked_mini as bench
import compare_text_readers as text
from audit_checked_mini import adjusted, batches
from read_printed_glyphs import PRIMARY
from run_hncd_config import load_config
from ocr_mech.config import digest, read, save
from ocr_mech.interventions.printed_words import panels
from ocr_mech.metrics import printed_glyphs as glyph
from ocr_mech.metrics.omni_upstream import REVISIONS, upstream_pairs
from ocr_mech.report.evidence_tables import MODELS, write_table


# In each pair the first character completes the phrase. Neither label enters registration.
PAIRS = (
    ("郑老师发现", "已己", "经到点放学"),
    ("菜摊上还有西", "瓜爪", "和几个青椒"),
    ("星期天去公", "园圆", "放蓝色风筝"),
    ("凌晨海面的", "风凤", "浪突然增大"),
    ("工人今天换", "洗洒", "全部防尘布"),
    ("请把桌上的", "茶荼", "杯洗干净再放回"),
    ("地铁施工需", "要耍", "临时占用车道"),
    ("我们决定向", "东冬", "多走几公里"),
    ("清点仓库的", "木本", "板还有多少"),
    ("工厂决定扩", "建健", "旧车间北墙"),
    ("我们现在准", "备各", "修理洗衣机"),
    ("远处的路灯", "还环", "在一闪一闪"),
)


def render(path, size, string, quality):
    face = ImageFont.truetype(str(path), size=size)
    im = Image.new("L", ((len(string)+2)*size, 3*size), 255)
    ImageDraw.Draw(im).text((size, size//2), string, fill=0, font=face)
    if quality == "blur":
        im = im.filter(ImageFilter.GaussianBlur(.09*size))
    elif quality == "reduced":
        smaller = (im.width//2, im.height//2)
        im = im.resize(smaller, Image.Resampling.LANCZOS).resize(im.size, Image.Resampling.BICUBIC)
    elif quality != "clean":
        raise ValueError("Unknown image quality")
    return im.convert("RGB")


def examine_controls(path, bank, quality):
    """The same two alternatives, changing only the character in the input pixels."""
    stats = {m: Counter() for m in glyph.METHODS}
    common = Counter()
    for i, (left, choices, right) in enumerate(PAIRS):
        size = (18, 24, 31)[i % 3]
        labels = [left+c+right for c in choices]
        values, trace = {}, []
        for n, c in enumerate(choices + "\u3000"):
            im = render(path, size, left+c+right, quality)
            boxes = [list(box) for box, _, _ in panels(im)]
            info = None
            if len(boxes) == 1:
                line = [dict(rect=boxes[0], text=labels[1])]
                edit, = glyph.examine(im, labels[0], line, bank)
                info = edit["evidence"]
            common["images"] += 1
            common["localized"] += int(info is not None)
            trace.append(None if info is None else [boxes[0], info["font"], info["transform"]])
            values[n] = info
        common["pairs"] += 1
        common["same_fit"] += trace[0] is not None and trace[0] == trace[1]
        for method, counts in stats.items():
            original, other, blank = (glyph.allowed(method, values[j]) for j in range(3))
            counts.update(fixed=other, harmed=original, tracks=other and not original, blank=blank,
                          correct=1+other-original)
    return [dict(method=method, **common, **counts) for method, counts in stats.items()]


def controls(args, bank):
    known = {digest(f) for f in args.font}
    extra = {digest(f) for f in args.other}
    if not extra or extra & known or len(extra) != len(args.other):
        raise ValueError("Controls require distinct, unseen font files")
    for path in [args.font[0], *args.other]:
        known_font = int(digest(path) in known)
        for condition in ("clean", "reduced", "blur"):
            results = examine_controls(path, bank, condition)
            print(path.name, condition, next(r for r in results if r["method"] == PRIMARY), flush=True)
            for stats in results:
                yield dict(font=path.name, in_bank=known_font, quality=condition, **stats)


def variants(cases, data, lines, bank, tokenizer, limit):
    """All proposed texts are fixed before scoring. Only their identifiers link to labels."""
    out = {}
    for case in cases:
        if case.kind != "paragraph":
            continue
        k = case.key
        before = data[k]["pred"]
        inputs = lines[k] if any(map(glyph.han, before)) else []
        with Image.open(case.path) as im:
            edits = glyph.examine(im.convert("RGB"), before, inputs, bank)
        results = {m: glyph.apply(before, edits, m, tokenizer, limit) for m in glyph.METHODS}
        out[k] = dict(before=before, original=data[k]["original"], changes=edits,
                      decisions=results, extra_lines=len(inputs))
    return out


def compare(groups, data, model, split, upstream, records):
    for method in glyph.METHODS:
        estimates = {
            k: dict(original=v["before"], spaced=v["original"], pred=v["decisions"][method]["pred"],
                    pp6=v["extra_lines"]) for k, v in data.items()
        }
        for r in bench.summarize(groups, estimates, model, upstream):
            metric = records[model, r["dataset"], r["task"]]
            if not (isclose(r["spaced"], float(metric["baseline"]), abs_tol=1e-12, rel_tol=0)
                    and isclose(r["baseline"], float(metric["score"]), abs_tol=1e-12, rel_tol=0)):
                raise ValueError("Different original or checked endpoint")
            items = [data[q["sample_id"]] for (name, _), batch in groups.items() for q in batch
                     if (bench.scoring.LOCAL | bench.scoring.DATASETS)[name] == r["dataset"]]
            if len(items) != r["n"]:
                raise ValueError("Missing observations")
            scores = {k: v for k, v in r.items() if k not in ("spaced", "baseline", "pp6_forwards")
                      and not k.startswith("vs_spaced_")}
            scores.update(split=split, reference="checked", method=method, checked=r["baseline"],
                          baseline=r["spaced"], extra_lines=r["pp6_forwards"],
                          proposed=sum(len(v["changes"]) for v in items),
                          localized=sum(e["evidence"] is not None for v in items for e in v["changes"]),
                          accepted=sum(len(v["decisions"][method]["edits"]) for v in items),
                          refused=sum(v["decisions"][method]["refused"] for v in items))
            yield scores


def score(args, cfg, bank, files):
    upstream = upstream_pairs(args.upstream_root)
    inputs = {}
    source = args.root/"text-readers"/"inputs.json"
    files[str(source)] = digest(source)
    aux = read(source)
    for split in ("lock", "dev"):
        rows, cases = bench.roster(Path(cfg["bench_root"]), inputs, split)
        options = Namespace(config=args.config, device=args.device, output=source.parent,
                            root=args.root, cached=True)
        lines = text.collect(options, cfg, split, rows, cases, inputs)
        groups = batches(rows, cases, set(), paragraphs=True)
        if len(groups) != 4:
            raise ValueError("Incomplete split")
        out = args.root / ("checked-direct" if split == "lock" else "checked-dev")
        receipt = out/"scores.inputs.json"
        table = out/"scores.csv"
        metadata = read(receipt)
        files[str(receipt)], files[str(table)] = digest(receipt), digest(table)
        if (metadata["output"] != files[str(table)] or metadata["split"] != split
                or metadata["revisions"] != REVISIONS):
            raise ValueError("Changed mini scores")
        with table.open(encoding="utf8") as fp:
            records = {(r["model"], r["dataset"], r["task"]): r for r in csv.DictReader(fp)}
        scores = []
        verify = {}
        for model in MODELS:
            run = Namespace(device=args.device, output=out, cached=True, split=split)
            data = bench.inference(run, cfg, model, cases, verify)
            tok = AutoTokenizer.from_pretrained(cfg["models"][model]["path"], local_files_only=True)
            variants_out = variants(cases, data, lines, bank, tok, cfg["runtime"]["max_new_tokens"]["text"])
            file = args.output/split/(model+".json")
            save(file, variants_out)
            files[str(file)] = digest(file)
            scores.extend(compare(groups, variants_out, model, split, upstream, records))
        if any(metadata["inputs"][p] != stamp for p, stamp in verify.items()):
            raise ValueError("Changed checked prediction")
        files.update(verify)
        yield from adjusted(scores, 12*len(glyph.METHODS))
    if inputs != aux:
        raise ValueError("PP6 observations changed")
    files.update(inputs)


def run(args):
    bank = [glyph.Typeface(f) for f in args.font]
    if len({digest(f) for f in args.font}) != len(args.font):
        raise ValueError("Duplicate font")
    sources = [args.config, Path(__file__), Path(glyph.__file__), *args.font, *args.other]
    files = {str(k): digest(k) for k in sources}
    if args.controls:
        rows = list(controls(args, bank))
        target = args.output/"controls.csv"
    else:
        rows = list(score(args, load_config(args.config), bank, files))
        target = args.output/"scores.csv"
    print(write_table(rows, target), target)
    save(target.with_suffix(".inputs.json"), dict(inputs=files, output=digest(target), revisions=REVISIONS))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--root", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--output", type=Path, default=Path("runs/evidence/printed-glyphs"))
    cli.add_argument("--font", action="append", type=Path, required=True)
    cli.add_argument("--other", action="append", type=Path, default=[])
    cli.add_argument("--controls", action="store_true")
    cli.add_argument("--upstream-root", type=Path, default=Path("runs/tri_audit/dataset_scores"))
    run(cli.parse_args())

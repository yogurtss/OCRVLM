from pathlib import Path
from datetime import datetime, timezone
import time
import torch

from ..config import load, save, digest, adapter
from ..data.shuffle import variants, typeset, swap
from ..data.render import local_font
from ..metrics.behavior import distance, aligned_spans
from .common import write


def evaluate(gt, canonical, output, indices):
    text = "".join(output.split())
    spans = []
    aligned = aligned_spans(gt, text, [(i, i + 2) for i in indices])
    for i, observed in zip(indices, aligned):
        status = (
            "unaligned"
            if observed is None
            else "faithful"
            if observed == gt[i : i + 2]
            else "restored"
            if observed == canonical[i : i + 2]
            else "other"
        )
        spans.append(
            dict(
                start=i,
                stop=i + 2,
                visible=gt[i : i + 2],
                prior=canonical[i : i + 2],
                observed=observed,
                status=status,
            )
        )
    return dict(
        raw_output=output,
        normalized=text,
        cer=distance(gt, text) / len(gt),
        exact=text == gt,
        spans=spans,
        **{
            s: sum(r["status"] == s for r in spans)
            for s in ("faithful", "restored", "other", "unaligned")
        },
    )


@torch.inference_mode()
def run(profile, path, prepare_only):
    cfg = load(path)
    model = profile["model"]
    model["generation"]["max_new_tokens"] = cfg["max_new_tokens"]
    root = Path(profile["output_root"]) / "cases" / cfg["id"]
    root.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    if not prepare_only and model["model_id"] == "toy":
        raise ValueError(
            "Multiline recognition requires an OCR adapter. Use --prepare-only for rendering."
        )
    a = None if prepare_only else adapter(model)
    rows, spans = [], []
    lines = [
        "# 中文错序案例",
        "",
        "每对位置按原文从 0 开始计数。CER 和跨度判定忽略输出空白，原始输出见 JSON。",
        "",
        "| 版本 | 互换数 | 忠实 | 恢复 | 其他 | 未对齐 | CER |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item, name, indices in variants(cfg):
        canonical = item["canonical"]
        text = swap(canonical, indices)
        image, boxes = typeset(text, cfg)
        sample_id = item["id"] + "_" + name
        file = root / (sample_id + ".png")
        image.save(file)
        row = dict(
            sample_id=sample_id,
            image=file.name,
            canonical=canonical,
            gt=text,
            indices=indices,
            boxes=boxes,
            image_hash=digest(file),
            source=item["source"],
        )
        if a:
            result = evaluate(
                text, canonical, a.generate(a.prepare(image, (0, 0, *image.size))), indices
            )
            row.update(result)
            spans.extend(dict(sample_id=sample_id, **r) for r in result["spans"])
            lines.append(
                f"| [{sample_id}](#{sample_id}) | {len(indices)} | {result['faithful']} | "
                f"{result['restored']} | {result['other']} | {result['unaligned']} | {result['cer']:.4f} |"
            )
            print(name, text, "=>", result["normalized"], flush=True)
        rows.append(row)
    record = dict(case=cfg, font_hash=digest(local_font(cfg).path), samples=rows)
    if a:
        from ..cli import environment, command

        record.update(
            model=model,
            revision=a.revision,
            environment=environment(),
            git=command("git", "rev-parse", "HEAD"),
            timestamp=datetime.now(timezone.utc).isoformat(),
            seconds=time.monotonic() - start,
        )
        write(spans, root / "spans.parquet")
        valid = [s for s in spans if s["status"] != "unaligned"]
        restored = sum(s["status"] == "restored" for s in valid)
        record.update(
            total=len(spans),
            aligned=len(valid),
            restored=restored,
            srr=restored / len(valid) if valid else None,
            srr_lower=restored / len(spans) if spans else None,
        )
        lines += [
            "",
            f"共 {len(spans)} 处换位，可对齐 {len(valid)} 处，恢复 {restored} 处。"
            "只给最少编辑且优先减少增删的路径中边界唯一且输出等长的跨度计分。",
        ]
        for row in rows:
            lines += [
                "",
                "## " + row["sample_id"],
                "",
                f"![]({row['image']})",
                "",
                f"- 正常语序　{row['canonical']}",
                f"- 图像真值　{row['gt']}",
                f"- 模型转录　{row['normalized']}",
                f"- 交换起点　`{row['indices']}`",
            ]
        (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    save(root / ("results.json" if a else "examples.json"), record)
    print(root)

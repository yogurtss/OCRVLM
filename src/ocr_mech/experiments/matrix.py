"""Validated model × method plans and resumable per-GPU checkpoints."""

import json
import os
import re
from hashlib import sha256
from pathlib import Path

from ..config import read, save
from ..data.server import read_rows, write_rows
from ..progress import progress, tqdm


def choose(names, choices):
    if isinstance(names, str):
        names = [k.strip() for k in names.split(",")]
    if not names or len(set(names)) != len(names):
        raise ValueError(f"Empty or repeated selection {names}")
    for name in names:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or name not in choices:
            raise ValueError(f"Unknown selection {name!r}, available: {', '.join(choices)}")
    return names


def dependencies(method, opts):
    if opts.get("engine") == "filtered_fields":
        return [opts.get("parent_method", "line_prefilter")]
    if opts.get("engine") == "document_extent":
        return ["baseline", "document_evidence"]
    if opts.get("engine") == "detail_replay":
        return ["baseline", "bvce_c3e"]
    if opts.get("engine") not in (
        "cec",
        "replay",
        "view_replay",
        "view_fusion",
        "factorial",
        "partition",
        "document_evidence",
        "paragraph_coverage",
        "formula_phase",
        "edge_replay",
        "isolated_line",
        "center_read",
        "printed_agreement",
        "line_evidence",
        "guarded",
        "band_evidence",
        "selective",
        "spectrum",
        "focus",
    ):
        return []
    return ["baseline", "hncd_v2_full"] if method.startswith("expanded_") else ["baseline"]


def compatible(arch, options):
    engine = options.get("engine", "spatial")
    # Only the complete native text-line path can run on OvisOCR3. The
    # decoder rejects non-text tasks instead of scoring a silent fallback.
    if arch == "ovis" and engine == "selective" and options.get("spans"):
        return not options.get("second_view")
    if engine in (
        "edge_replay", "document_evidence", "document_extent", "isolated_line", "center_read",
        "line_prompt", "line_prefilter", "filtered_fields", "formula_phase",
        "printed_agreement", "paragraph_coverage",
    ):
        return arch in {"paddle", "ovis"}
    if engine == "bvce":
        if options.get("verify_mode", "c3e") not in ("c3e", "global"):
            raise ValueError(f"Unknown BVCE verification mode: {options['verify_mode']}")
        # The structural proposals use the Paddle OTSL token vocabulary and KV replay.
        return arch == "paddle"
    if engine in (
        "heads",
        "cec",
        "replay",
        "view_replay",
        "view_fusion",
        "detail_replay",
        "factorial",
        "partition",
        "line_evidence",
        "guarded",
        "band_evidence",
        "selective",
        "spectrum",
        "focus",
    ):
        return arch == "paddle"
    if engine == "dual":
        # OvisOCR3 mixes linear and full attention. Its history cannot be cropped per layer.
        return arch != "ovis" or not options.get("dsha_enabled", True)
    if engine != "spatial":
        raise ValueError(f"Unknown decoding engine {engine}")
    return True


def plan(cfg, models=None, methods=None, preset="core"):
    explicit = methods is not None
    optional = cfg.get("optional_methods", {})
    selected = choose(cfg["default_models"] if models is None else models, cfg["models"])
    if methods is None:
        if preset == "all":
            methods = [m for m in cfg["methods"] if m not in optional]
        else:
            choose([preset], cfg["presets"])
            methods = cfg["presets"][preset]
    requested = choose(methods, cfg["methods"] | optional)
    ordered = ["baseline"]
    for method in requested:
        if method in optional:
            cfg["methods"][method] = optional[method]
        for key in dependencies(method, cfg["methods"][method]):
            if key in optional:
                cfg["methods"][key] = optional[key]
            ordered.append(key)
        ordered.append(method)
    result = {}
    for name in selected:
        spec = cfg["models"][name]
        if spec["arch"] not in ("paddle", "ovis", "oxr"):
            raise ValueError(f"Unknown architecture for {name}")
        local = (
            spec["arch"] == "oxr"
            or spec.get("local_files_only")
            or Path(spec["path"]).is_absolute()
        )
        if not spec["path"] or (local and not Path(spec["path"]).is_dir()):
            raise ValueError(
                f"Missing checkpoint for {name}: {spec['path']!r}. OXR uses OCR_MODEL_OXR1."
            )
        result[name] = list(
            dict.fromkeys(m for m in ordered if compatible(spec["arch"], cfg["methods"][m]))
        )
    unsupported = [m for m in requested if not any(m in v for v in result.values())]
    if unsupported and (explicit or all(items == ["baseline"] for items in result.values())):
        raise ValueError(f"No compatible model for {unsupported}")
    return result


def bind_run(folder, cfg, name, methods, manifest, shards, merge_only):
    """Prevent mixing different splits, shard layouts, models or decoding parameters."""
    spec = cfg["models"][name]
    info = dict(
        model=spec,
        runtime=cfg["runtime"],
        seed=cfg["seed"],
        shards=shards,
        manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),
    )
    path = folder / "run.json"
    # Detect in-place changes to local weights without scanning gigabytes at every restart.
    local = {}
    for key in ("path", "adapter"):
        if key in spec and Path(spec[key]).is_dir():
            for file in sorted(Path(spec[key]).glob("*.safetensors")):
                stat = file.stat()
                local[str(file.resolve())] = [stat.st_size, stat.st_mtime_ns]
    if local:
        info["local_weights"] = local
    if path.exists():
        previous = read(path)
        known = previous.pop("methods")
        if previous != info:
            raise ValueError(f"Run settings changed in {path}. Choose another --output-root")
    elif merge_only or (folder.exists() and any(folder.glob("*.jsonl"))):
        raise ValueError(f"Missing provenance {path}")
    else:
        known = {}
    for key in methods:
        params = cfg["methods"][key].copy()
        if "heads" in params:
            params["head_ids"] = cfg["head_sets"][params["heads"]]
        if (key in known or merge_only) and known.get(key) != params:
            raise ValueError(f"Method {key} changed or missing in {path}")
        known[key] = params
    if not merge_only:
        save(path, dict(info, methods=known))


def part(folder, method, rank, count):
    return folder / f"{method}.shard{rank}of{count}.jsonl"


def checkpoint(path, rows, complete=False):
    allowed = {r["sample_id"] for r in rows}
    if not complete and not path.exists():
        return {}
    if not complete:
        # A worker can be killed in the middle of a UTF-8 line. Only newline-terminated
        # rows are committed. Never repair or drop malformed rows during final merge.
        with path.open("rb+") as stream:
            data = stream.read()
            if data and not data.endswith(b"\n"):
                stream.truncate(data.rfind(b"\n") + 1)
    seen = {p["sample_id"]: p for p in read_rows(path)}
    if seen.keys() - allowed or (complete and seen.keys() != allowed):
        raise ValueError(f"Unexpected or missing samples in {path} ({len(seen)}/{len(allowed)})")
    if any(not isinstance(r.get("pred"), str) for r in seen.values()):
        raise ValueError(f"Invalid predictions in {path}")
    return seen


def merge(folder, method, rows, shards):
    preds = {}
    for rank in range(shards):
        path = part(folder, method, rank, shards)
        preds.update(checkpoint(path, rows[rank::shards], complete=True))
    dest = folder / f"{method}.jsonl"
    write_rows(dest, (preds[r["sample_id"]] for r in rows))
    return dest


def worker(cfg, matrix, suites, rank, count, gpu, progress_lock=None):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    import torch

    from .benchmark import Decoder

    if progress_lock is not None:
        tqdm.set_lock(progress_lock)
    torch.manual_seed(cfg["seed"])
    for name, methods in matrix.items():
        decoder = None
        for folder, manifest in suites:
            rows = read_rows(manifest)[rank::count]
            suite = folder.relative_to(cfg["output_root"]).parts[0]
            mixed = len({row["source"] for row in rows}) > 1
            for method in methods:
                path = part(folder / name, method, rank, count)
                done = checkpoint(path, rows) if cfg["runtime"]["resume"] else {}
                label = f"GPU {gpu} [{rank + 1}/{count}] {suite} {name}/{method}"
                if path.exists() and len(done) == len(rows):
                    tqdm.write(f"{label} cached {len(done)}/{len(rows)}")
                    continue
                deps = {
                    key: checkpoint(part(folder / name, key, rank, count), rows, True)
                    for key in dependencies(method, cfg["methods"][method])
                }
                with path.open("a" if done else "w", encoding="utf8") as out:
                    pending = (row for row in rows if row["sample_id"] not in done)
                    bar = progress(
                        pending, label, initial=len(done), total=len(rows), position=rank
                    )
                    for row in bar:
                        sid = row["sample_id"]
                        if mixed:
                            bar.set_postfix_str(row["source"], refresh=False)
                        if decoder is None:
                            decoder = Decoder(cfg, cfg["models"][name], "cuda:0")
                        pred = decoder.predict(
                            Path(cfg["bench_root"]) / row["image"],
                            row,
                            method,
                            {k: v[sid] for k, v in deps.items()},
                        )
                        pred.update(
                            {k: cfg["provenance"][k] for k in ("experiment_id", "config_sha256")}
                        )
                        print(json.dumps(pred, ensure_ascii=False), file=out, flush=True)
        del decoder
        torch.cuda.empty_cache()

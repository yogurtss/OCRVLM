"""Score fixed predictions. No inference or model selection from evaluation labels."""

from __future__ import annotations

import csv
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from classical_branches import branch_record
from classical_evidence import evidence, protocol
from run_hncd_config import load_config
from transformers import AutoTokenizer

from ocr_mech.experiments import classical as job
from ocr_mech.interventions import ink_views, visual_decode
from ocr_mech.interventions import word_branches as branches
from ocr_mech.metrics import classical_trial as scoring


def save_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(name for r in rows for name in r))
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def validate(root, split):
    locks = job.read("configs/datasets/classical_pairs.lock.json")
    if split in ("flow", "insert"):
        extra = job.read(f"configs/datasets/classical_{split}.lock.json")
        locks["splits"][split] = extra
        locks["code"].update(extra["code"])
    folder = root / "spans"
    spec = job.read(folder / "settings.json")
    if spec["code"] != protocol([])["code"] or locks["templates"] != spec["fonts"]:
        raise ValueError("Different font or geometry scoring code")
    for path, h in locks["code"].items():
        if job.digest(path) != h:
            raise ValueError(f"Different frozen rule {path}")
    if split in locks["splits"]:
        path = root / "pages" / f"{split}.jsonl"
        if job.digest(path) != locks["splits"][split]["manifest"]:
            raise ValueError("Unexpected evaluation pages")


def previous(folder, page, source):
    key = job.fingerprint([page["sha256"], source])
    identity = {
        "image": page["sha256"],
        "source": source,
        "settings": job.digest(folder / "settings.json"),
    }
    return job.checkpoint(folder / key[:2] / (key + ".json"), identity)["pred"]


def historical(path, pins):
    if job.digest(path) != pins[str(path)]:
        raise ValueError(f"Changed historical predictions {path}")
    return job.read(path)


class Results:
    def __init__(self, args, cfg, model, split):
        self.args = args
        self.root = args.root
        self.model = model
        self.split = split
        self.archive = split in ("lock", "dev")
        self.limit = cfg["runtime"]["max_new_tokens"]["text"]
        self.folder = self.root / "paired" / model
        path = Path(cfg["models"][model]["path"])
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.ctx = SimpleNamespace(
            tok=tokenizer, encode=lambda s: tokenizer.encode(s, add_special_tokens=False)
        )
        self.notes = job.read("configs/datasets/spelling_neighbors.lock.json").get(split, {})
        self.counters = Counter()
        self.max_drift = 0.0
        if self.archive:
            self.pins = job.read(args.archive / "final-audit" / "mini.inputs.json")["inputs"]
            archive = args.archive / "final-audit" / split / f"{model}.json"
            self.past = historical(archive, self.pins)
        self.reads = self.root / "reads" / model
        if not args.static:
            settings = job.read(self.folder / "settings.json")
            if (
                settings["spec"]["model"] != model
                or settings["code"] != job.files([branches.__file__])
                or settings["spec"]["runtime"]["max_new_tokens"]["text"] != self.limit
            ):
                raise ValueError("Wrong branch reader")
            if (
                not self.archive
                and settings["spec"] != job.read(self.reads / "native" / "settings.json")["spec"]
            ):
                raise ValueError("Different draft and branch readers")

    def references(self, row):
        if self.archive:
            data = self.past[row["sample_id"]]["texts"]
            source = data["baseline"]
            fn = self.args.archive / "text-readers" / self.split / f"{row['index']:03d}.json"
            pp = historical(fn, self.pins)
            if (
                pp["identity"]["identity"] != row["sample_id"]
                or self.pins[str(row["path"])] != row["sha256"]
            ):
                raise ValueError("Unmatched auxiliary reader")
            texts = {
                "native": source,
                "pp6": "\n".join(line["text"] for line in pp["result"]),
                "reference": data["support_single"],
                "checked": data["checked"],
                "checked_reference": data["support_checked"],
            }
            ids = branches.enc(self.ctx, source)
            capped = ids is None or len(ids) >= self.limit
        else:
            baseline = job.record(self.reads / "native", row)
            source = baseline["pred"]
            capped = baseline["truncated"]
            texts = {
                "native": source,
                "pp6": job.record(self.root / "pp6", row)["pred"],
                "reference": previous(self.root / "reference" / self.model, row, source),
            }
        if self.args.views:
            for view in ink_views.VIEWS:
                obs = job.record(self.reads / view, row)
                if view == "native":
                    if obs["pred"] != source:
                        raise ValueError(f"Changed native prediction {row['sample_id']}")
                    capped = obs["truncated"]
                texts[view] = obs["pred"]
                self.counters[view + "_capped"] += int(obs["truncated"])
        return texts, {"pred": source, "truncated": capped}

    def page(self, row):
        texts, draft = self.references(row)
        if getattr(self.args, "checked", False):
            if not self.archive or self.args.static:
                raise ValueError("Need archived joint OCR and branch scores")
            checked = texts["checked"]
            ids = branches.enc(self.ctx, checked)
            draft = {"pred": checked, "truncated": ids is None or len(ids) >= self.limit}
            extra, actions = self.propose(
                row, {"native": checked, "reference": texts["checked_reference"]}, draft
            )
            for method in ("pool", "guided", "combine"):
                texts["checked_" + method] = extra[method]
            return texts, {"checked_guided": actions["guided"], "checked_pool": actions["pool"]}
        return self.propose(row, texts, draft)

    def propose(self, row, texts, draft):
        source = texts["native"]
        obs = evidence(self.root / "spans", row["sha256"], source)
        edits = {}
        self.counters.update(
            pages=1,
            matched=len(obs["words"]),
            gaps=sum(w.get("recovered", False) for w in obs["words"]),
        )
        scores = {}

        def replay(history, edit, tail):
            idx = edit["start"]
            if source != history + edit["old"] + tail:
                raise ValueError("Different prefix")
            if idx not in scores:
                result = branch_record(self.folder, row, source, edit)
                scores[idx] = result
                self.counters["attempts"] += 1
                if "skipped" in result:
                    self.counters["skipped"] += 1
                else:
                    self.max_drift = max(self.max_drift, result["query_drift"])
                    self.counters["different_length"] += int(len(set(result["lengths"])) > 1)
            return scores[idx]

        methods = list(visual_decode.STATIC)
        if not self.args.static:
            methods.extend([*visual_decode.REPLAY, "no_gaps"])
        for name in methods:
            entries = obs
            mode = name
            if name == "no_gaps":
                entries = {"words": [w for w in obs["words"] if not w.get("recovered")]}
                mode = "guided"
            outcome = visual_decode.search(
                self.ctx, None, draft, entries, self.limit, mode, replay=replay
            )
            texts[name] = outcome["pred"]
            edits[name] = outcome["edits"]
        if "guided" in texts:
            kept = visual_decode.extend_support(source, texts["reference"], edits["guided"])
            combined = visual_decode.finish(self.ctx, texts["reference"], kept, self.limit)
            texts["combine"] = combined["pred"]
            self.counters["accepted"] += len(edits["guided"])
            self.counters["extra"] += len(combined["edits"])
        return texts, edits

    def audit(self, rows):
        observations = []
        local = {}
        for row in rows:
            key = row["sample_id"]
            texts, edits = self.page(row)
            local[key] = texts
            scores = scoring.measure(row, texts, edits, self.notes.get(key))
            observations.append((row, scores))
        file = self.args.out / f"{self.split}-{self.model}.json"
        job.save(
            file,
            {
                "inputs": [r["sha256"] for r in rows],
                "counts": dict(self.counters),
                "max_drift": self.max_drift,
                "texts": local,
            },
        )
        print(self.model, self.split, dict(self.counters), self.max_drift, flush=True)
        return observations


def main(args):
    cfg = load_config(args.config)
    summary = []
    for split in args.splits:
        validate(args.root, split)
        rows = job.roster(args.root, Path(cfg["bench_root"]), split)
        data = {}
        for model in args.models:
            data[model] = Results(args, cfg, model, split).audit(rows)
            summary.extend(scoring.aggregate(data[model], model, split))
        if split == "transfer" and not args.static and set(args.models) == set(scoring.MODELS):
            save_table(args.out / "primary.csv", scoring.primary_tests(data))
    save_table(args.out / "scores.csv", summary)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/classical"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--archive", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--models", nargs="+", default=["paddle18"])
    cli.add_argument("--splits", nargs="+", required=True)
    cli.add_argument("--static", action="store_true", help="Skip all VLM branch interventions")
    cli.add_argument("--views", action="store_true")
    cli.add_argument("--checked", action="store_true", help="Start from the earlier PP6 joint read")
    main(cli.parse_args())

"""Run the earlier support_single policy from a fixed draft, without repeating generation."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import read_advance as advance
import read_letter_templates as letters
import read_ocr_repair as repair
import read_print_support as support
import read_registered as registration
import read_shape_check as shape
import read_word_residual as residual
from classical_branches import draft
from run_hncd_config import load_config
from transformers import AutoTokenizer

from ocr_mech.experiments import classical as job


class Reference:
    def __init__(self, path, fonts, limit):
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.limit = limit
        self.width = repair.match.glyphs.Advances(fonts[0])
        self.geometry = shape.geometry.alphabet(fonts[0])
        self.templates = letters.rules.Templates(fonts[0])
        self.fit = repair.rules.WordFit(fonts[0])
        self.reg = registration.rules.Registered(fonts)

    def read(self, image, source):
        t, cap = self.tok, self.limit
        first = shape.check(image, source, t, cap, self.width, self.geometry)
        options = letters.review(image, source, first, t, cap, self.templates, controls=True)
        _, words = repair.decide(image, source, first["pred"], options, t, cap, self.fit)
        wide = advance.review(
            image, source, words[repair.rules.MAIN]["pred"], self.templates, self.fit, t, cap
        )
        before = wide["results"][advance.rules.MAIN]["pred"]
        observations = {"layout": None, "registered": [], "initial": []}
        if registration.allowed(t, cap, source) and registration.allowed(t, cap, before):
            observations = self.reg.observe(image, source)
        method = registration.rules.MAIN
        record = registration.review(source, before, observations, t, cap, (method,))
        edits = record["results"][method]
        details = []
        if edits["edits"]:
            details = residual.rules.observe(image, observations, self.reg, edits["edits"])
        name = residual.rules.MAIN
        decided = residual.decide(source, before, edits, observations, details, t, cap, (name,))
        previous = decided[name]["pred"]
        notes = (
            support.rules.evidence(image, source, previous, self.reg) if source != previous else []
        )
        accepted = support.rules.select(source, previous, notes)
        return support.apply(source, accepted, t, cap)


@lru_cache(maxsize=1)
def reader(path, fonts, limit):
    return Reference(path, fonts, limit)


def process(request):
    path, fonts, limit, folder, page, source, expected = request

    def generate():
        obj = reader(path, fonts, limit)
        return obj.read(job.image_of(page), source)

    key = job.fingerprint([page["sha256"], source])
    identity = {
        "image": page["sha256"],
        "source": source,
        "settings": job.digest(folder / "settings.json"),
    }
    result = job.checkpoint(folder / key[:2] / (key + ".json"), identity, generate)
    if expected is not None and result["pred"] != expected:
        raise ValueError(f"Previous method did not reproduce {key}")
    return bool(result["edits"])


def collect(args):
    cfg = load_config(args.config)
    path = Path(cfg["models"][args.model]["path"])
    limit = cfg["runtime"]["max_new_tokens"]["text"]
    fonts = tuple(args.fonts)
    folder = args.root / "reference" / args.model
    sources = [__file__]
    for m in (advance, letters, repair, support, registration, residual, shape, repair.match):
        sources.append(m.__file__)
        if hasattr(m, "rules"):
            sources.append(m.rules.__file__)
    job.settings(
        folder,
        {
            "fonts": [job.digest(p) for p in fonts],
            "limit": limit,
            "tokenizer": job.digest(path / "tokenizer.json"),
            "sources": job.files(sources),
        },
    )
    requests = {}
    for split in args.splits:
        rows = job.roster(args.root, Path(cfg["bench_root"]), split)
        baseline = split in ("lock", "dev")
        earlier = (
            job.read(args.archive / "final-audit" / split / (args.model + ".json"))
            if baseline
            else {}
        )
        for r, text, _ in draft(
            args.root, "baseline" if baseline else "native", args.model, split, rows, args.archive
        ):
            expected = earlier[r["sample_id"]]["texts"]["support_single"] if baseline else None
            page = {k: r[k] for k in ("sha256", "path")}
            requests[r["sha256"], text] = (path, fonts, limit, folder, page, text, expected)
    n = 0
    with ProcessPoolExecutor(args.jobs) as pool:
        for i, applied in enumerate(pool.map(process, requests.values()), 1):
            n += applied
            if i % 50 == 0 or i == len(requests):
                print(args.model, i, len(requests), n, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--root", type=Path, default=Path("runs/classical"))
    cli.add_argument("--model", default="paddle18")
    cli.add_argument("--fonts", type=Path, nargs=2, required=True)
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument("--splits", nargs="+", required=True)
    cli.add_argument("--archive", type=Path, default=Path("runs/evidence"))
    collect(cli.parse_args())

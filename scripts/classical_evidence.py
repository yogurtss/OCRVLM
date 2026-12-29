"""Read the same frozen text with the edit lattice. Cache per image and original transcript."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

from ocr_mech.data import glyph_strips
from ocr_mech.experiments import classical as job
from ocr_mech.interventions import glyph_paths
from ocr_mech.metrics import (
    glyph_evidence,
    glyph_neighbors,
    letter_templates,
    print_alignment,
    registered_edit,
    word_fit,
    word_residual,
)


@lru_cache(maxsize=1)
def engine(fonts):
    return glyph_evidence.GlyphReader(fonts)


def protocol(fonts):
    modules = (
        glyph_strips,
        glyph_paths,
        glyph_evidence,
        print_alignment,
        registered_edit,
        word_fit,
        word_residual,
        glyph_neighbors,
        letter_templates,
    )
    return {
        "fonts": [job.digest(p) for p in fonts],
        "code": job.files([m.__file__ for m in modules]),
    }


def evidence(folder, sha, text, callback=None):
    identity = {"image": sha, "source": text, "settings": job.digest(folder / "settings.json")}
    stamp = job.fingerprint(identity)
    return job.checkpoint(folder / stamp[:2] / f"{stamp}.json", identity, callback)


def process(request):
    fonts, folder, page, text = request

    def generate():
        im = job.image_of(page)
        reader = engine(fonts)
        t = perf_counter()
        obs = reader.inspect(im, text)
        return dict(**obs, seconds=perf_counter() - t)

    return evidence(folder, page["sha256"], text, generate)["seconds"]


def collect(args):
    fonts = tuple(args.fonts)
    folder = args.root / args.folder
    job.settings(folder, protocol(fonts))
    requests = {}
    for split in args.splits:
        rows = job.roster(args.root, args.bench, split)
        for model in args.models:
            if args.source != "native":
                data = job.read(args.archive / "final-audit" / split / f"{model}.json")
            for row in rows:
                if args.source == "native":
                    record = job.record(args.root / "reads" / model / "native", row)
                    text = record["pred"]
                else:
                    text = data[row["sample_id"]]["texts"][args.source]
                bare = {k: row[k] for k in ("sha256", "path")}
                requests[row["sha256"], text] = (fonts, folder, bare, text)
    with ProcessPoolExecutor(args.jobs) as pool:
        for i, _ in enumerate(pool.map(process, requests.values()), 1):
            if i % 50 == 0 or i == len(requests):
                print(args.source, i, "/", len(requests), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--fonts", type=Path, nargs="+", required=True)
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument("--root", type=Path, default=Path("runs/classical"))
    cli.add_argument("--folder", default="spans")
    cli.add_argument("--archive", type=Path, default=Path("runs/evidence"))
    cli.add_argument("--bench", type=Path, default=Path("data/benchmarks"))
    cli.add_argument("--source", choices=["native", "baseline", "checked"], default="native")
    cli.add_argument("--splits", nargs="+", required=True)
    cli.add_argument("--models", nargs="+", default=["paddle18"])
    collect(cli.parse_args())

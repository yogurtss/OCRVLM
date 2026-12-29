"""Export aggregate counts only. Example images remain with the local viewer in runs/."""

from argparse import ArgumentParser
from pathlib import Path

from ocr_mech.report.classical_accuracy import build_accuracy
from ocr_mech.report.classical_summary import summarize, viewer

if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("runs/classical"))
    cli.add_argument("--out", type=Path, default=Path("runs/classical/tables"))
    args = cli.parse_args()
    data = summarize(args.root, args.out)
    viewer(args.root, data, Path(__file__).with_suffix(".html"), args.root / "results.html")
    build_accuracy(
        args.root,
        data,
        Path(__file__).with_name("classical_accuracy.html"),
        args.root / "accuracy.html",
    )
    print(len(data), "aggregates", args.root / "results.html")
    print("Accuracy and individual examples", args.root / "accuracy.html")

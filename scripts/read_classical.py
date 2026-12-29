"""Read English paragraphs or monospaced, unpunctuated Chinese lines."""

import json
from argparse import ArgumentParser
from pathlib import Path

from PIL import Image
from run_hncd_config import load_config

from ocr_mech.experiments.classical_reader import METHODS, ClassicalReader

WINDOWS = Path("/mnt/c/Windows/Fonts")
LATIN = Path.home() / ".TinyTeX/texmf-dist/fonts/opentype/public/lm/lmroman10-regular.otf"
FONTS = [WINDOWS / "times.ttf", LATIN, WINDOWS / "arial.ttf", WINDOWS / "georgia.ttf"]
HANZI = [WINDOWS / name for name in ("msyh.ttc", "simhei.ttf", "simsun.ttc")]


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    cli.add_argument("--model", choices=["paddle18", "paddle16"], default="paddle18")
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--fonts", nargs=4, type=Path, default=FONTS)
    cli.add_argument(
        "--extra-font",
        type=Path,
        action="append",
        default=[],
        help="Append a local English template to the four base fonts. Repeat as needed.",
    )
    cli.add_argument("--hanzi-fonts", nargs=3, type=Path, default=HANZI)
    cli.add_argument(
        "--method",
        choices=METHODS,
        default="guided",
        help="Only pp6_protect, pp6_local and hanzi_vote use PP-OCRv6",
    )
    cli.add_argument("images", type=Path, nargs="+")
    args = cli.parse_args()
    if args.extra_font and args.method.startswith("hanzi_"):
        cli.error("Use --hanzi-fonts to select Chinese templates")
    fonts = [*args.fonts, *args.extra_font]
    needed = args.hanzi_fonts if args.method.startswith("hanzi_") else fonts
    for path in [*needed, *args.images]:
        if not path.is_file():
            cli.error(f"Missing local file {path}")
    reader = ClassicalReader(
        load_config(args.config), args.model, args.device, fonts, args.hanzi_fonts
    )
    for i, p in enumerate(args.images):
        with Image.open(p) as page:
            result = reader.read(page, args.method)
        print(json.dumps(dict(index=i, **result), ensure_ascii=False, allow_nan=False), flush=True)

#!/usr/bin/env python3
"""Regenerate the manuscript figures from the same CSV rows as the tables."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from ocr_mech.report.ocr_evidence import render  # noqa: E402


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("stops", "routes", "scores", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--formats", nargs="+", choices=["svg", "png", "pdf"], default=["svg"])
    p.add_argument("--cohort", default="followup")
    p.add_argument("--words", type=Path, help="Combined real, matched and ordinary word scores")
    p.add_argument("--positions", type=Path, nargs=3, metavar=("FIRST", "SECOND", "NATURAL"))
    args = p.parse_args()
    systems = dict(
        cover_lines="Prefix fusion",
        evidence_lines="Extent + spans",
        isolated_line="Masked re-read",
        isolated_checked="Mask + fusion",
    )
    if args.cohort == "transfer":
        systems = dict(
            longest_raw="Longest line",
            cover_lines="Prefix fusion",
            center_read="Center re-read",
            clipped_line="Edge check",
            clipped_both="Check + fusion",
        )
    render(**vars(args), systems=systems)

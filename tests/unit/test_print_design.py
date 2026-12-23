from pathlib import Path
from collections import Counter, defaultdict

import pytest

from ocr_mech.config import load
from ocr_mech.data.print_study import design
from ocr_mech.data.shuffle import allowed, swap
from ocr_mech.experiments.print_study import shard_rows

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


@pytest.mark.parametrize(
    "name,total,swaps", [("smoke", 48, 24), ("pilot", 252, 144), ("full", 4608, 2880)]
)
def test_print_design(name, total, swaps):
    cfg = load(CONFIGS / f"print_{name}.yaml")
    rows = list(design(cfg))
    assert rows == list(design(cfg))
    samples = {r["sample_id"]: r for r in rows}
    assert len(samples) == len(rows) == total
    assert sum(r["condition"] == "swap" for r in rows) == swaps
    starts, contexts = defaultdict(set), defaultdict(set)
    for row in rows:
        if row["condition"] != "swap":
            continue
        ref = samples[row["reference"]]["gt"]
        start = row["start"]
        original = cfg["dataset"]["items"][row["poem"]][1]
        assert start in allowed(original, False)
        assert row["gt"] == swap(ref, [start])
        assert ref[start : start + 2] == original[start : start + 2]
        assert (ref == original) == (row["context"] == "original")
        assert Counter(ref) == Counter(original)
        assert all(ref[i] == c for i, c in enumerate(original) if c in "。，")
        starts[row["poem"]].add(start)
        contexts[row["poem"], row["position"], row["context"]].add((start, ref))
    assert {len(s) for s in starts.values()} == {cfg["print"]["positions_per_poem"]}
    assert all(len(c) == 1 for c in contexts.values())


def test_holdout_and_shards():
    replay, full = [load(CONFIGS / f"print_{name}.yaml") for name in ("smoke", "full")]
    assert not {p[1] for p in replay["dataset"]["items"]} & {p[1] for p in full["dataset"]["items"]}
    rows = list(design(full))
    parts = [shard_rows(rows, i, 5) for i in range(5)]
    assert sum(map(len, parts)) == len(rows)
    assert sum(len({r["poem"] for r in part}) for part in parts) == 48
    assert len({r["sample_id"] for part in parts for r in part}) == len(rows)
    with pytest.raises(ValueError):
        shard_rows(rows, 5, 5)


def test_size_contrast_is_paired_by_poem_and_position():
    import pandas as pd
    from ocr_mech.report.print_study import size_effect

    cfg = load(CONFIGS / "print_full.yaml")
    rows = list(design(cfg))
    for row in rows:
        row["restored"] = int(row["size"] == 12 and row["poem"] < 24 and row.get("position") == 0)
    df = pd.DataFrame(rows)
    result = size_effect(df[df.condition == "swap"], cfg)
    assert result["n"] == 48
    assert result["mean"] == pytest.approx(0.1)

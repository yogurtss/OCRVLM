from pathlib import Path

import pandas as pd
import pytest
import torch

from ocr_mech.cli import execute, STAGES
from ocr_mech.config import load, read, adapter
from ocr_mech.experiments.common import Context
from ocr_mech.interventions.path import mediation, edge_edits

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OCR_FONT", raising=False)
    config = load(ROOT / "configs/toy.yaml")
    config["limits"].update(groups=4, mech_groups=3, bootstrap=20, random_controls=1)
    execute("prepare", config)
    return config


def test_pipeline_and_resume(cfg):
    root = Path(cfg["output_root"])
    with pytest.raises(RuntimeError):
        execute("run", cfg, "exp2")
    for stage in STAGES:
        execute("run", cfg, stage)
    execute("report", cfg)
    state = read(root / "run_manifest.json")
    assert state["stages"]["exp1"]["results"]["flips"] == 6
    patches = pd.read_parquet(root / "exp2/patch_effects.parquet")
    assert {"self", "matched_random", "irrelevant"} <= set(patches.control)
    assert patches[patches.control == "self"].effect.abs().max() == 0
    assert len(patches.direction.unique()) == 3
    selected = read(root / "exp3/head_sets.json")
    assert [0, 0] in selected["visual"]
    assert any([1, h] in selected["prior"] for h in (1, 2))
    paths = pd.read_parquet(root / "exp4/path_effects.parquet")
    visual = paths[
        (paths.sender == "head.0.0") & (paths.factor == "visual") & (paths.control == "selected")
    ]
    assert set(visual.method) == {"receiver_mediation", "edge_path_patching"}
    assert visual.aligned_effect.min() > 0
    assert (root / "summary.md").exists()
    execute("run", cfg, "exp4")
    assert state == read(root / "run_manifest.json")
    cfg["seed"] += 1
    with pytest.raises(ValueError):
        execute("run", cfg, "exp1")


def test_hook_cleanup_and_no_dependency(cfg):
    execute("run", cfg, "behavior")
    a = adapter(cfg["model"])
    a.bind(cfg["dataset"])
    ctx = Context(cfg, a, Path(cfg["output_root"]), Path("data/toy"))
    q = next(ctx.groups())
    names = ["head.0", "mlp.0", "norm.0"]
    base, donor = [q.forward(k, names) for k in ("AA", "BA")]
    assert torch.equal(base.logits, q.forward("AA", edits={"head.0": base.cache["head.0"]}).logits)
    with pytest.raises(ValueError, match="shape"):
        q.forward("AA", names, {"head.0": torch.zeros(1, 1)})
    with pytest.raises(KeyError):
        q.forward("AA", ["head.0", "unknown"])
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in a.model.modules())
    assert torch.equal(base.logits, q.forward("AA").logits)
    # Head 3 is disconnected by its zero output projection.
    result = mediation(q, "AA", base, donor, 0, 3)
    assert result["ME"] == result["BE"] == result["TE"] == 0
    edits = edge_edits(a, [(0, 3)], base.cache, donor.cache, q.prepared["AA"])
    assert torch.equal(q.forward("AA", edits=edits).logits, base.logits)


def test_resume_at_group_boundary(cfg, tmp_path):
    import random
    from ocr_mech.experiments.common import checkpointed_groups

    execute("run", cfg, "behavior")
    a = adapter(cfg["model"])
    a.bind(cfg["dataset"])
    ctx = Context(cfg, a, Path(cfg["output_root"]), Path("data/toy"))
    rng = random.Random(102)
    rows = []
    for i, q in enumerate(checkpointed_groups(ctx, tmp_path, rows, rng=rng)):
        if i == 1:
            break
        rows.append(rng.random())
    recovered = []
    restored = random.Random(102)
    for q in checkpointed_groups(ctx, tmp_path, recovered, rng=restored):
        recovered.append(restored.random())
    assert recovered == [rows[0], rng.random(), rng.random()]


def test_resume_behavior_decoding(cfg, monkeypatch):
    from ocr_mech.adapters.toy import ToyAdapter

    calls = 0
    original = ToyAdapter.generate

    def interrupt(self, *args):
        nonlocal calls
        calls += 1
        if calls == 26:  # 24 images, then interrupt on the second crop.
            raise RuntimeError("interrupted")
        return original(self, *args)

    monkeypatch.setattr(ToyAdapter, "generate", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        execute("run", cfg, "behavior")
    execute("run", cfg, "behavior")
    assert calls == 24 + 8 + 1

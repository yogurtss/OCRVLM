from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from PIL import Image

from ocr_mech.config import load, read
from ocr_mech.experiments import documents
from ocr_mech.data.documents import rows
from ocr_mech.report.documents import paired_effects, summarize_effects

ROOT = Path(__file__).resolve().parents[2]


def test_resume_and_audit(monkeypatch, tmp_path):
    cfg = load(ROOT / "configs/documents/smoke.yaml")
    cfg["output_root"] = str(tmp_path)
    cfg["study"]["styles"] = ["clear"]

    def fake_render(row, cfg, font):
        row["boxes"] = [[i, 0, i + 1, 1] for i in range(len(row["gt"]))]
        return Image.new("L", (len(row["gt"]), 1))

    monkeypatch.setattr(
        "ocr_mech.data.documents.local_font", lambda cfg: SimpleNamespace(path=__file__)
    )
    monkeypatch.setattr("ocr_mech.data.documents.render", fake_render)
    records = list(rows(cfg))
    calls = []

    class Fake:
        revision = "stub"

        def info(self):
            return {"frozen": True}

        def prepare(self, *args):
            return SimpleNamespace(mapping=SimpleNamespace(grid=(1, 1)), meta={})

        def generate(self, p):
            if len(calls) == 1 and not getattr(self, "failed", False):
                self.failed = True
                raise RuntimeError("interrupted")
            p.meta.update(generated_ids=[1], truncated=False)
            r = records[len(calls)]
            calls.append(r["sample_id"])
            return r["canonical"]

    a = Fake()
    monkeypatch.setattr(documents, "adapter", lambda _: a)
    documents.run(cfg, "prepare")
    with pytest.raises(RuntimeError, match="interrupted"):
        documents.run(cfg, "behavior")
    with pytest.raises(ValueError, match="Complete behavior"):
        documents.run(cfg, "trace")
    documents.run(cfg, "behavior")
    documents.run(cfg, "behavior")
    assert len(calls) == 4
    assert read(tmp_path / "behavior.json")["status"] == "complete"
    spans = pd.read_parquet(tmp_path / "spans.parquet")
    assert len(spans.query("status=='restored'")) == 4
    assert (tmp_path / "state_pairs.csv").is_file()
    a.revision = "changed"
    with pytest.raises(ValueError, match="identical"):
        documents.run(cfg, "behavior")
    a.revision = "stub"
    (tmp_path / records[0]["image"]).write_bytes(b"bad")
    with pytest.raises(ValueError, match="Image changed"):
        documents.run(cfg, "behavior")
    cfg["seed"] += 1
    with pytest.raises(ValueError, match="Inputs changed"):
        documents.run(cfg, "prepare")


def test_crossed_prior_and_compensation(tmp_path):
    scores = []
    for img in "AB":
        for visual in "AB":
            for prefix in ("gt", "cue_A", "cue_B"):
                cue = img if prefix == "gt" else prefix[-1]
                margin = (
                    (5 if visual == "A" else -5)
                    + (1 if img == "A" else -1)
                    + (2 if cue == "A" else -2)
                )
                scores.append(
                    dict(
                        doc="c",
                        experiment="context",
                        style="mask",
                        prefix=prefix,
                        cue=img,
                        state=visual,
                        margin=margin,
                    )
                )
    paired_effects(tmp_path, pd.DataFrame(scores))
    stats = pd.read_csv(tmp_path / "context_effects.csv")
    assert set(stats.beta_V) == {10}
    assert stats.groupby("factor").beta_P.mean().to_dict() == {"both": 6, "image": 2, "prefix": 4}
    df = pd.DataFrame(
        [
            dict(sample_id="x", index=0, factor="ablation", method=name, delta=d)
            for name, d in [("zero_4", -1), ("late", -1), ("first_late", -4)]
        ]
    )
    summarize_effects(tmp_path, df, {"heads": [4]})
    assert pd.read_csv(tmp_path / "compensation.csv").interaction[0] == -2


def test_remote_holds_local_window():
    items = list(rows(load(ROOT / "configs/documents/remote.yaml")))
    p = items[0]["targets"][0]["start"]
    assert len({r["gt"][p - 12 : p + 14] for r in items[1:]}) == 1
    assert [r["count"] for r in items] == [0, 1, 10, 10, 10]
    assert items[2]["gt"][p:] == items[1]["gt"][p:]
    assert items[3]["gt"][:p] == items[1]["gt"][:p]

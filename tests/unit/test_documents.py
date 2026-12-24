from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image, ImageChops

from ocr_mech.config import load, save
from ocr_mech.data.align import evidence
from ocr_mech.data.documents import rows, render
from ocr_mech.experiments.document_trace import mapped, token_windows
from ocr_mech.metrics.documents import score_document
from ocr_mech.adapters.base import PreparedInput
from ocr_mech.interventions.document import block_direct
from ocr_mech.tracing.sites import HeadSpec, Site

ROOT = Path(__file__).resolve().parents[2]


def config(name):
    return load(ROOT / f"configs/documents/{name}.yaml")


def test_design_and_split():
    images = list(rows(config("main")))
    assert len(images) == 630
    assert 150 <= min(len(r["gt"]) for r in images) <= max(len(r["gt"]) for r in images) <= 250
    assert len(set(r["canonical"] for r in images)) == 30
    assert len({(r["split"], r["doc"]) for r in images}) == 30
    assert len({(r["split"], r["doc"][:-1]) for r in images}) == 5
    assert {r["count"] for r in images} == {0, 1, 3, 5, 10}
    for r in images:
        if r["state"] in ("early", "middle", "late"):
            assert sum(a != b for a, b in zip(r["gt"], r["canonical"], strict=True)) == 2
        if r["state"].startswith("n") and r["state"] != "normal":
            assert r["targets"][0]["changed_on"]
        assert len(r["gt"]) == len(r["canonical"])


def test_variants_and_gaps():
    assert {len(r["gt"]) for r in rows(config("length"))} == {10, 30, 50, 100, 200, 500}
    assert {r["count"] for r in rows(config("density"))} == {0, 1, 2, 5, 10, 20}
    for r in rows(config("history")):
        a, b = r["targets"]
        assert b["start"] - a["stop"] == r["gap"]
        assert r["gt"][b["start"] : b["stop"]] == b["visible"]
    cols = config("position")["study"]["columns"]
    colmap = {"start": 0, "middle": cols // 2, "end": cols - 2, "wrap": cols - 1, "paragraph": 0}
    for r in rows(config("position")):
        if r["experiment"] == "layout":
            assert (r["pad"] + r["targets"][0]["start"]) % cols == colmap[r["placement"]]


def test_variable_length_and_local_scoring():
    for r in rows(config("types")):
        if r["count"]:
            assert score_document(r, r["canonical"])["spans"][0]["status"] == "restored"
            assert score_document(r, r["gt"])["spans"][0]["status"] == "faithful"
    r = next(r for r in rows(config("history")) if r["state"] == "AB")
    a, b = r["targets"]
    p = a["start"]
    out = r["canonical"][:p] + r["canonical"][p + 1 :]
    result = score_document(r, out)
    assert [m["status"] for m in result["spans"]] == ["unaligned", "restored"]
    assert score_document(r, "额" + r["canonical"])["outside_cer"] > 0


def test_external_hand_pair(tmp_path):
    cfg = config("hand")
    file = tmp_path / "index.json"
    save(file, [dict(id="s", split="test", x="ba", y="ab", k=0)])
    cfg["study"]["external"] = str(file)
    with pytest.raises(ValueError):
        list(rows(cfg))
    save(file, [dict(id="s", split="test", x="右左", y="左右", k=0)])
    Image.new("L", (50, 30), color=101).save(tmp_path / "s.png")
    row = list(rows(cfg))[-1]
    assert row["style"] == "hand"
    img = render(row, cfg, None)
    assert img.size == (50, 30)
    assert row["boxes"] == [[0, 0, 25, 30], [25, 0, 50, 30]]


def test_local_blur_and_mask_do_not_leak():
    cfg = config("context")
    cfg["study"]["styles"] = ["clear", "mild", "mask"]
    cfg["study"]["columns"] = 8
    r = list(rows(cfg))[:3]
    for item in r:
        item.update(gt="abcdefgX", pad=0)
        item["targets"][0].update(start=7, stop=8)
    images = [render(item, cfg, "DejaVuSans.ttf") for item in r]
    for img in images[1:]:
        diff = ImageChops.difference(images[0], img)
        assert diff.getbbox()
        diff.paste(0, r[0]["boxes"][-1])
        assert not diff.getbbox()


def test_union_wrap_and_token_merges():
    ev = evidence((40, 20), (0, 0, 40, 20), (1, 4, 8), 2, list(range(10, 18)))
    p = PreparedInput({}, 20, ev, "")
    mapped_p = mapped(p, (40, 20), [(30, 0, 40, 10), (0, 10, 10, 20)], 2)
    assert mapped_p.mapping.target == (13, 14)

    def decode(ids, **kwargs):
        return "".join(["一周", "\n", "左右", "。"][i] for i in ids)

    a = SimpleNamespace(processor=SimpleNamespace(decode=decode))
    assert list(token_windows(a, [0, 1, 2, 3], 2, 4)) == [(2, 2, 4)]


def test_block_direct_recomputes_weighted_value_and_cleans_up():
    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.v_proj = torch.nn.Identity()
            self.o_proj = torch.nn.Linear(2, 2, bias=False)
            self.o_proj.weight.data.copy_(torch.eye(2))

        def forward(self, x):
            self.v_proj(x)
            return torch.zeros(1, 2, 2), torch.full((1, 2, 2, 2), 0.5)

    mod = Attention()
    a = SimpleNamespace(sites={"attn.0": Site(mod)}, head_spec=lambda i: HeadSpec(2, 1, 1))
    with pytest.raises(RuntimeError):
        with block_direct(a, SimpleNamespace(query=1), [0], [0]):
            y, _ = mod(torch.tensor([[[3.0], [9.0]]]))
            assert y.tolist() == [[[0, 0], [9, 9]]]
            raise RuntimeError
    assert not mod._forward_hooks and not mod.v_proj._forward_hooks

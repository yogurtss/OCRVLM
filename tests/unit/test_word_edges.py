from pathlib import Path
import sys
from types import SimpleNamespace

from PIL import Image
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import probe_word_edges as probe
import read_edge_words as edge


IMAGE = Image.fromarray(np.arange(1296).reshape(12, 36, 3).astype("uint8"))
EDIT = dict(start=0, end=4, old="mill", new="nill", box=[8, 1, 28, 11], support=["gap", "raw"])


@pytest.mark.parametrize("side,new", [("left", "nill"), ("right", "mile")])
def test_preserve_spaced_coordinates_ink_and_far_control(side, new):
    edit = dict(EDIT, new=new)
    assert edge.boundary(edit) == side
    views, p = edge.variants(IMAGE, edit)
    assert p == 5
    for name in edge.VIEWS:
        im = np.asarray(views[name])
        assert im.shape == np.asarray(views["blank"]).shape
        assert np.array_equal(im[:, p:-p], np.asarray(views["unpadded"]))
    near, far = [np.asarray(views[k]) for k in ["near", "far"]]
    if side == "right":
        near, far = far, near
    assert np.array_equal(near[:, :p], np.asarray(IMAGE)[1:11, 3:8])
    assert np.array_equal(far[:, -p:], np.asarray(IMAGE)[1:11, 28:33])
    assert np.array_equal(near[:, -p:], np.asarray(views["blank"])[:, -p:])
    assert np.array_equal(far[:, :p], np.asarray(views["blank"])[:, :p])
    assert sorted(views["near"].tobytes()) == sorted(views["mirror"].tobytes())
    assert views["near"].tobytes() != views["mirror"].tobytes()


def test_select_only_resolved_edge_proposals():
    inner = dict(EDIT, new="mall")
    assert edge.active("mill", "mall", [inner]) == [inner]
    assert edge.boundary(inner) is None
    assert not edge.active("mill", "mill", [EDIT])
    with pytest.raises(ValueError):
        edge.active("mill", "mine", [EDIT])
    with pytest.raises(ValueError):
        edge.variants(IMAGE, inner)
    with pytest.raises(ValueError):
        edge.variants(IMAGE, dict(EDIT, box=[-1, 1, 3, 5]))
    with pytest.raises(ValueError):
        edge.boundary(dict(EDIT, new="mill"))


def test_require_confirmation_on_the_correct_side():
    responses = iter(["nill", "(mill", "nill.", "nill", "nill", "mill"])
    ctx = SimpleNamespace(
        encode=list, tok=SimpleNamespace(decode=lambda ids, **kw: "".join(ids)),
        prepare=lambda images, task: images,
        greedy=lambda batch, limit: iter([dict(pred=next(responses), truncated=False)]),
    )
    pp6 = SimpleNamespace(read=lambda image: ("nill", None))
    result = edge.inspect(ctx, pp6, IMAGE, "mill", [EDIT], 512, controls=True)
    decisions = result["decisions"]
    for view in ("edge_near", "edge_both", "inner_only"):
        assert decisions[view]["pred"] == "mill"
    for view in ("edge_far", "edge_mirror", "edge_blank"):
        assert decisions[view]["pred"] == "nill"
    stats = edge.outcomes(result["readings"])
    assert stats["vlm_near_old"] == stats["joint_mirror_new"] == 1
    assert stats["joint_near_old"] == 0
    assert not edge.supported("nill", dict(pred="nill", truncated=True))


def test_no_eligible_edge_preserves_the_previous_output():
    prior = dict(texts=dict(baseline="mill", spaced_check="mill", expanded_spaced="mall"),
                 edits=[], checks={"expanded_spaced": 3}, offered=3, auxiliary_calls=10,
                 words=3, strips=1, refused={"expanded_spaced": 0}, added={"expanded_spaced": 1},
                 verified={"expanded_spaced": 1})
    combined = probe.combine(prior, None)
    assert {combined["texts"][m] for m in edge.METHODS} == {"mall"}
    assert combined["checks"][edge.PRIMARY] == 3 and combined["boundaries"] == 0

from pathlib import Path
import sys
from types import SimpleNamespace

from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import probe_distributed as probe


OLD = dict(start=0, end=5, old="clean", new="clecn", box=[0, 0, 15, 4])


def parent(raw="clean"):
    return dict(route="original", movable=False, choices=dict(
        baseline=raw, printed_agreement="clecn", local_first=raw, block_check=raw, review=raw,
        printed_first="clecn",
    ))


def prediction(text):
    return dict(pred=text, truncated=False, ids=[])


class Context:
    def __init__(self, *predictions):
        self.outputs = iter(predictions)
        self.sizes = []
        self.tok = SimpleNamespace(decode=lambda ids, **kwargs: "".join(ids))

    def prepare(self, images, task):
        self.sizes.append(images[0].size)
        return task

    def greedy(self, batch, limit):
        assert batch == "text" and limit == 48
        yield prediction(next(self.outputs))

    def encode(self, text):
        return list(text)


def test_boundary_punctuation_is_not_committed_to_the_output():
    record = prediction("cl ecn.")
    assert not probe.supports("distributed", OLD, record)
    assert probe.supports("distributed_trim", OLD, record)
    assert not probe.supports("distributed_trim", OLD, prediction("Clecn"))
    assert not probe.supports("distributed_trim", OLD, {**record, "truncated": True})
    assert not probe.supports("closer", OLD, prediction("c�ecn"))
    assert probe.supports("closer", OLD, prediction("clecm"))
    assert not probe.supports("closer", OLD, prediction("cleon"))


@pytest.mark.parametrize("method,outputs,calls", [
    ("distributed", ["cl ec n"], 1), ("spaced_check", ["clecn"], 1),
    ("spaced_check", ["clean", "clecn"], 2), ("two_trim", ["cl ecn."], 1),
])
def test_one_policy_only_generates_its_required_views(method, outputs, calls):
    ctx = Context(*outputs)
    data = probe.inspect(ctx, Image.new("RGB", (18, 4)), dict(pred="clecn", edits=[OLD]),
                         parent(), 512, methods=[method])
    assert data["decisions"][method] == dict(pred="clecn", refused=0, cost=calls)
    assert len(ctx.sizes) == calls
    assert set(ctx.sizes) == {(18, 4)}


def test_budget_failure_restores_the_unmodified_whole_block_route():
    p = parent()
    p.update(route="grid", movable=True)
    p["choices"]["block_check"] = "longer"
    assert probe.needed(p)
    output = probe.decide(Context(), p, [OLD], [{"spaced": prediction("clecn")}], "distributed", 5)
    assert output == dict(pred="longer", refused=1, cost=1)
    p.update(movable=False)
    assert not probe.needed(p)
    with pytest.raises(ValueError, match="Unexpected"):
        probe.combine(p, {})


def test_control_views_shared_without_counting_them_as_deployed_work():
    ctx = Context("clean", "clean", "clecn")
    data = probe.inspect(ctx, Image.new("RGB", (18, 4)), dict(pred="clecn", edits=[OLD]),
                         parent(), 512, methods=probe.POLICIES)
    got = probe.combine(parent(), data)
    assert len(ctx.sizes) == 3
    assert got["texts"]["distributed"] == got["texts"]["spaced_check"] == "clecn"
    assert got["costs"]["distributed"] == 1 and got["costs"]["spaced_check"] == 2
    data["decisions"]["local_first"]["pred"] = "bad"
    with pytest.raises(ValueError, match="gap-only"):
        probe.combine(parent(), data)

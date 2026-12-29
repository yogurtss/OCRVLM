from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from ocr_mech.config import save, digest
from ocr_mech.metrics.omni_upstream import REVISIONS

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import audit_repair_mini as audit


def item(raw="start", joint="joint"):
    return dict(single=dict(source=raw, pred="first", shaped="shape1", templated="template1"),
                combined=dict(source=joint, pred="second", shaped="shape2", templated="template2"))


def test_nonparagraph_output_equals_its_own_start():
    record = item("first", "second")
    a = audit.alternatives(record, "table")
    assert a["baseline"] == a[audit.SINGLE] and a["checked"] == a[audit.COMBINED]
    for scope in ("line", "formula", "table"):
        with pytest.raises(ValueError):
            audit.alternatives(item(), scope)


def test_positions_do_not_mix_the_two_origins():
    earlier = dict.fromkeys(audit.known.ARMS, "unchanged")
    earlier.update(original="start", checked="joint")
    row = audit.positions({"q": earlier}, {"q": item()})["q"]
    assert row["shape_checked"] == "shape2" and row["templates_single"] == "template1"
    assert row[audit.SINGLE] == "first" and row[audit.COMBINED] == "second"
    assert len(audit.TESTS) == 9 and len(set(audit.PAIRS)) == len(audit.PAIRS)
    with pytest.raises(ValueError):
        audit.positions({"q": earlier}, {"q": item("joint", "start")})


def test_repair_receipt_rejects_mutation_or_missing_key(tmp_path):
    file = tmp_path/"repair-dev"/"toy.json"
    save(file, dict(a=item()))
    proof = file.with_name("inputs.json")
    save(proof, dict(inputs={str(file): digest(file)}, outputs={}, revisions=REVISIONS, split="dev"))
    case = SimpleNamespace(key="a")
    def load():
        return audit.load_outputs(tmp_path, "dev", [case], ["toy"], {})
    assert load()["toy"]["a"] == item()
    case.key = "b"
    with pytest.raises(ValueError):
        load()
    case.key = "a"
    save(file, dict(a=item("changed")))
    with pytest.raises(ValueError):
        load()

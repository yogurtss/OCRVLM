from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import profile_ocr_repair as trial


def test_whole_word_cost_and_reference_are_for_the_final_reader():
    selection = [("a", "g", SimpleNamespace(key="p")), ("b", "h", SimpleNamespace(key="q"))]
    reading = dict(single=dict(source="A", shaped="B", templated="C", pred="D"),
                   combined=dict(source="E", shaped="F", templated="G", pred="H"))
    ref = trial.expected(selection, {c.key: reading for _, _, c in selection})
    native, joint = ref["p", "original"], ref["p", "checked"]
    h = trial.timing.prior.bench.direct.fingerprint
    assert native == dict(native=h("A"), source=h("A"), before=h("B"), final=h("D"))
    assert joint == dict(native=h("A"), source=h("E"), before=h("F"), final=h("H"))
    records = [dict(base=b, key=k, repeat=j, start_s=1., geometry_s=.2, word_s=.3,
                    calls=int(b == "checked"), **item)
               for (k, b), item in ref.items() for j in range(2)]
    outputs = list(trial.summarize(selection, records, ref))
    assert len(outputs) == 6
    for row in outputs:
        assert row["word_s"] == pytest.approx(.3) and row["ratio"] == pytest.approx(1.5)
        assert row["drift"] == row["repeat_drift"] == 0
        assert "template_s" not in row
    records[-1]["final"] = h("G")
    assert list(trial.summarize(selection, records, ref))[-1]["drift"] == 1
    with pytest.raises(ValueError):
        list(trial.summarize(selection, records[:-1], ref))

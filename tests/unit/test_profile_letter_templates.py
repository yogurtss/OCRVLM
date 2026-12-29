from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import profile_letter_templates as bench


def test_combined_timings_compare_to_the_correct_request_and_repetition():
    rows = [("A", "g", SimpleNamespace(key="a")), ("B", "g", SimpleNamespace(key="b"))]
    pred = {(c.key, name): dict(final=name) for _, _, c in rows for name in bench.BASES}
    sample = [dict(base=b, key=c.key, repeat=j, final=b, start_s=(1 if b == "original" else 2),
                   geometry_s=.1, template_s=.1, calls=int(b == "checked"))
              for _, _, c in rows for b in bench.BASES for j in (0, 1)]
    sample[-1]["final"] = "drift"
    output = list(bench.summarize(rows, sample, pred))
    assert len(output) == 6
    summary = output[-1]
    assert summary["source"] == "all" and summary["mean_s"] == pytest.approx(2.2)
    assert summary["relative"] == pytest.approx(1.1) and summary["ratio"] == pytest.approx(2.2)
    assert summary["repeat_drift"] == summary["drift"] == 1 and summary["calls"] == 4
    for bad in (sample[:-1], sample+sample[:1], [dict(sample[0], calls=1), *sample[1:]],
                [*sample[:-1], dict(sample[-1], template_s=float("inf"))]):
        with pytest.raises(ValueError):
            list(bench.summarize(rows, bad, pred))


def test_checkpoint_wraps_only_its_reader_and_keeps_attribute_access(monkeypatch):
    class Stage:
        def __init__(self, reader=None):
            self.reader = reader
            self.limit = 512

        def read(self, path):
            if self.reader is None:
                return dict(prior_text=path, shaped="extra", pred="final", pp6_forwards=0)
            return self.reader.read(path)

    log = []
    def sync():
        log.append(True)

    base = bench.Checkpoint(Stage(), sync)
    middle = bench.Checkpoint(Stage(base), sync)
    reader = Stage(middle)
    clock = iter([0., 1., 1.1, 1.3])
    monkeypatch.setattr(bench, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    values = bench.observe(reader, "a", sync)
    assert len(log) == 4 and base.limit == 512
    assert values["template_s"] == pytest.approx(.2)
    assert values["start_s"] == 1 and values["geometry_s"] == pytest.approx(.1)
    assert values["native"] == values["source"] != values["final"]

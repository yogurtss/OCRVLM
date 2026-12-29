"""Check the boundary between the glyph audit and cached PP6 line extraction."""

from argparse import Namespace
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import audit_printed_glyphs as audit


def test_verify_with_config_that_created_the_pp6_cache(monkeypatch, tmp_path):
    args = Namespace(root=tmp_path, config=tmp_path/"custom.yaml", device="cpu", upstream_root=tmp_path)
    args.config.write_text("seed: 17\n")
    path = tmp_path/"text-readers"/"inputs.json"
    path.parent.mkdir()
    path.write_text("{}")
    monkeypatch.setattr(audit, "upstream_pairs", lambda root: None)
    monkeypatch.setattr(audit.bench, "roster", lambda *args: ([], []))

    class EndOfCheck(Exception):
        pass

    def collect(options, cfg, split, rows, cases, inputs):
        assert options.cached and options.output == path.parent
        assert options.device == args.device and options.root == args.root
        assert audit.text.grid.protocol(options)["config"] == audit.digest(args.config)
        raise EndOfCheck()

    monkeypatch.setattr(audit.text, "collect", collect)
    with pytest.raises(EndOfCheck):
        next(audit.score(args, {"bench_root": tmp_path}, None, {}))

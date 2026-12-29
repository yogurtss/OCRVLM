from pathlib import Path
from types import SimpleNamespace

import pytest

from ocr_mech.config import read, save


@pytest.fixture
def path_for(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from probe_printed_blocks import entry_path

    def get(key, model="pp6"):
        return entry_path(SimpleNamespace(root=tmp_path), "mini", {"sample_id": key}, model)

    return get


def test_ordinary_cache_names_stay_readable(path_for):
    key = "条" * 82
    path = path_for(key)
    assert path.name == key + ".json"
    assert path.parent.name == "pp6"
    save(path, dict(a=1))
    assert read(path) == {"a": 1}


def test_count_utf8_bytes_and_space_for_atomic_write(path_for):
    name = "文" * 83
    first = path_for(name)
    assert first.parent.name == "_by_digest"
    assert first != path_for(name + "1")
    assert first.name == path_for(name, "paddle18").name
    assert first.parent != path_for(name, "paddle18").parent
    save(first, dict(a=1))
    assert read(first) == {"a": 1}
    assert path_for("a/b").parent == path_for("a\\b").parent == first.parent

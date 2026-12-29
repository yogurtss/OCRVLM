from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ocr_mech.experiments import classical
from ocr_mech.interventions.ink_views import otsu, transform


def test_ink_views_control_same_grid_and_polarity():
    image = Image.fromarray(np.array([[[0, 127, 255], [30, 60, 90]]], dtype=np.uint8))
    assert transform(image, "native").tobytes() == image.tobytes()
    a, b, c = (transform(image, key) for key in ("gray3", "rgb3", "bgr3"))
    assert a.size == b.size == c.size == (6, 3)
    assert list(np.asarray(b)[0, :3, 0]) == [0, 127, 255]
    assert list(np.asarray(c)[0, :3, 0]) == [255, 127, 0]
    assert list(np.asarray(a)[0, :3, 0]) == [127] * 3
    gray = image.convert("L")
    assert len({transform(gray, v).tobytes() for v in ("gray3", "rgb3", "bgr3")}) == 1
    with pytest.raises(ValueError):
        transform(image, "unknown")


def test_otsu_separates_ink_and_preserves_blank():
    gray = np.array([[5, 15], [249, 245]], dtype=np.uint8)
    assert otsu(gray).tolist() == [[0, 0], [255, 255]]
    gray[:] = 128
    assert np.array_equal(otsu(gray), gray)


def test_checkpoint_rejects_a_changed_source_or_result(tmp_path: Path):
    folder = tmp_path / "reader"
    classical.settings(folder, {"view": "native"})
    row = {"sha256": "image"}
    assert classical.record(folder, row, lambda: "hello") == "hello"
    assert classical.record(folder, row) == "hello"
    with pytest.raises(ValueError):
        classical.settings(folder, {"view": "otsu"})
    file = folder / "image.json"
    file.write_text(file.read_text().replace("hello", "edited"))
    with pytest.raises(ValueError):
        classical.record(folder, row)

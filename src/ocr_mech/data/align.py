from dataclasses import dataclass
from math import ceil, floor

from PIL import ImageDraw


class AlignmentError(ValueError):
    pass


def candidates(encode, prefix, pair):
    base = list(encode(prefix))
    ids = []
    for token in pair:
        full = list(encode(prefix + token))
        if full[: len(base)] != base:
            raise AlignmentError("prefix_retokenized")
        if len(full) != len(base) + 1:
            raise AlignmentError("not_single_token")
        ids.append(full[-1])
    if ids[0] == ids[1]:
        raise AlignmentError("identical_ids")
    return tuple(ids)


@dataclass(frozen=True)
class Evidence:
    grid: tuple
    raw: tuple
    merged: tuple
    image_ids: tuple

    @property
    def target(self):
        return tuple(self.image_ids[i] for i in self.merged)


def region(size, box, rows, cols):
    w, h = size
    x, y, r, b = box
    if not (0 <= x < r <= w and 0 <= y < b <= h):
        raise AlignmentError("invalid_box")
    return tuple(
        i * cols + j
        for i in range(floor(y * rows / h), ceil(b * rows / h))
        for j in range(floor(x * cols / w), ceil(r * cols / w))
    )


def evidence(size, box, grid, merge, ids):
    t, h, w = grid
    if t != 1 or h % merge or w % merge or len(ids) != h * w // merge**2:
        raise AlignmentError("grid_mismatch")
    return Evidence(
        (h // merge, w // merge),
        region(size, box, h, w),
        region(size, box, h // merge, w // merge),
        tuple(ids),
    )


def overlay(image, box, mapping, path):
    copy = image.convert("RGB")
    draw = ImageDraw.Draw(copy)
    h, w = mapping.grid
    for i in range(h * w):
        y, x = divmod(i, w)
        draw.rectangle(
            (
                x * copy.width / w,
                y * copy.height / h,
                (x + 1) * copy.width / w - 1,
                (y + 1) * copy.height / h - 1,
            ),
            outline="red" if i in mapping.merged else "lightblue",
        )
    draw.rectangle(box, outline="green", width=2)
    copy.save(path)

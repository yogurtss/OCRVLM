"""Progress on stderr for matrix jobs and offline reports."""

import os
import sys

from tqdm import tqdm


class _LogLines:
    """Turn terminal refreshes into plain log records for Slurm and nohup."""

    def write(self, message):
        if line := message.strip():
            print(line, file=sys.stderr, flush=True)

    def flush(self):
        sys.stderr.flush()


def progress(items, label, *, unit="sample", initial=0, total=None, position=0):
    terminal = sys.stderr.isatty()
    return tqdm(
        items,
        desc=label,
        unit=unit,
        initial=initial,
        total=total,
        position=position if terminal else 0,
        dynamic_ncols=terminal,
        file=sys.stderr if terminal else _LogLines(),
        ascii=not terminal,
        mininterval=0.5 if terminal else 30,
        miniters=1,
        disable=os.environ.get("OCR_PROGRESS") == "0",
    )

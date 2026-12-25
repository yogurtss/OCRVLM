"""Cross visible column count and forced span on matched synthetic images."""
import json
from pathlib import Path

import torch

from ..adapters.context_paddle import ContextPaddle
from ..data.width_pairs import width_pair
from .cec_mini import ROOT, write
from .cec_table_width import OUTPUT, span


@torch.inference_mode()
def run(version):
    torch.manual_seed(20261225)
    info = json.loads((ROOT / f"paddle{version}/meta.json").read_text())
    model = ContextPaddle(Path(info["model"]))
    cells = [model.tok.convert_tokens_to_ids(t) for t in ("<fcel>", "<nl>")]
    rows = []
    for n in (4, 8, 12, 14):
        for family in range(4):
            for ruled in (False, True):
                images, title, header = width_pair(n, family, ruled)
                visual = model.visual(model.prepare(images, "table"))
                margins = {}
                for name, prior in (("short", span(title, n)), ("long", span(title, n+1)),
                                    ("omit", "")):
                    ids = model.encode(prior + header)
                    inp = model.extend(visual, [ids])
                    hidden = model.lm(**inp, use_cache=False).last_hidden_state
                    logits = model.head(hidden[:, -1]).float()
                    margins[name] = (logits[:, cells[0]] - logits[:, cells[1]]).tolist()
                rows.append(dict(width=n, family=family, ruled=ruled, **margins))
    path = OUTPUT / f"paddle{version}"
    path.mkdir(parents=True, exist_ok=True)
    write(path / "pairs.jsonl", rows)
    for name, a, b in (("correct", "short", "long"), ("conflict", "long", "short"),
                       ("omit", "omit", "omit")):
        print(version, name, sum(int(r[a][0] < 0) + int(r[b][1] > 0) for r in rows),
              "/", len(rows)*2, flush=True)


if __name__ == "__main__":
    for v in (18, 16):
        run(v)

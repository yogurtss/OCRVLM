"""Optional independent line recognizer. The PaddleOCR-VL weights are untouched."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import torch
from torch.nn.functional import ctc_loss

from ..config import digest

REPO = "PaddlePaddle/PP-OCRv6_medium_rec_safetensors"
REVISION = "024cad6a831de75c2c3c26e711ba8c4a82ccd24b"
FILES = {
    "config.json": "aa5f351b4a7df95cc4953f013d53a6d44205f1bb0aee0ec7eb243d1d8fae1c27",
    "preprocessor_config.json": "2b24fa36f548893f26a931cf44f1a1a6b2b14ed7e2f8f8e28e6848801a8278db",
    "model.safetensors": "5f43c16f2a684b1d2284662178bdb604febd3d6bfdb5ca73828d08d0f7c0c3e9",
}


def path_log_probs(probabilities, alphabet, strings):
    """Sum all valid monotone CTC alignments without normalizing the pruned alphabet.

    Compute only columns for blank and the requested labels. The tensor moved to
    host is T x (#distinct labels + 1), never T x vocabulary size x #hypotheses.
    Return None on unsupported characters or impossible paths, never a zero loss.
    """
    distinct = list(dict.fromkeys(strings))
    valid = [
        s
        for s in distinct
        if s
        and all(alphabet.get(c, 0) > 0 for c in s)
        and len(s) + sum(a == b for a, b in pairwise(s)) <= len(probabilities)
    ]
    result = dict.fromkeys(distinct)
    if not valid:
        return result
    lookup = {ch: i + 1 for i, ch in enumerate(sorted(set("".join(valid))))}
    ids = [0] + [alphabet[c] for c in lookup]
    pr = probabilities.index_select(1, torch.tensor(ids, device=probabilities.device))
    logp = pr.float().cpu().log()
    labels = torch.tensor([lookup[ch] for s in valid for ch in s])
    scores = -ctc_loss(
        logp[:, None].expand(-1, len(valid), -1),
        labels,
        [len(logp)] * len(valid),
        [len(s) for s in valid],
        reduction="none",
    )
    for s, score in zip(valid, scores, strict=True):
        if torch.isfinite(score):
            result[s] = float(score)
    return result


class LineCTC:
    def __init__(self, root, device):
        from transformers import PPOCRV6SmallRecForTextRecognition, PPOCRV6SmallRecImageProcessor

        root = Path(root)
        for file, expected in FILES.items():
            if not (root / file).is_file() or digest(root / file) != expected:
                raise ValueError(f"Expected {REPO}@{REVISION} file {file} in {root}")
        self.model = (
            PPOCRV6SmallRecForTextRecognition.from_pretrained(
                root, local_files_only=True, use_safetensors=True
            )
            .eval()
            .requires_grad_(False)
            .to(device)
        )
        self.processor = PPOCRV6SmallRecImageProcessor.from_pretrained(root, local_files_only=True)
        self.device = device
        self.chars = self.processor.character_list
        self.alphabet = {c: i for i, c in enumerate(self.chars)}
        if self.chars[0] != "blank" or len(self.alphabet) != len(self.chars):
            raise ValueError("Invalid blank or ambiguous character table")

    @torch.inference_mode()
    def read(self, image):
        inputs = self.processor(image.convert("RGB"), return_tensors="pt").to(self.device)
        prob = self.model(**inputs).last_hidden_state[0]
        return self.greedy(prob), prob

    def greedy(self, prob):
        labels = prob.argmax(-1).unique_consecutive().tolist()
        return "".join(self.chars[t] for t in labels if t)

    @torch.inference_mode()
    def read_bands(self, images):
        """Emit per-line probabilities in small batches to bound T x vocabulary memory."""
        for index in range(0, len(images), 4):
            batch = images[index : index + 4]
            inputs = self.processor(batch, return_tensors="pt").to(self.device)
            probs = self.model(**inputs).last_hidden_state
            for p in probs:
                yield self.greedy(p), p

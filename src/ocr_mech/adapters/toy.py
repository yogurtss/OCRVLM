"""A fixed, inspectable attention circuit over a synthetic bitmap alphabet."""

import torch
from torch import nn
import numpy as np

from .base import BaseAdapter, PreparedInput
from ..data.render import glyph, local_font
from ..data.align import evidence
from ..tracing.sites import Site, HeadSpec


class Readout(nn.Module):
    def forward(self, x):
        return x.chunk(4, -1)[-1]


class Attention(nn.Module):
    def __init__(self, d, layer):
        super().__init__()
        self.v_proj = nn.Identity()
        self.o_proj = nn.Linear(4 * d, 4 * d, bias=False)
        with torch.no_grad():
            self.o_proj.weight.zero_()
            for i, gain in enumerate(((1, 0, 0), (0, 0.8, 0.8), (0, 0, 0))[layer]):
                self.o_proj.weight[-d:, i * d : (i + 1) * d] = gain * torch.eye(d)

    def forward(self, x, target):
        n = x.size(1)
        v = self.v_proj(x).reshape(1, n, 4, -1).transpose(1, 2)
        weights = torch.zeros(1, 4, n, n)
        weights[0, range(4), -1, [target, 0, n - 1, n - 1]] = 1
        result = (weights @ v).transpose(1, 2).reshape(1, n, -1)
        return self.o_proj(result), weights


class Amplify(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.gain = 0.3 if layer == 0 else 0.1

    def forward(self, x):
        y = torch.zeros_like(x)
        y.chunk(4, -1)[-1].copy_(self.gain * torch.relu(x.chunk(4, -1)[-1]))
        return y


class Block(nn.Module):
    def __init__(self, dim, layer):
        super().__init__()
        self.attn = Attention(dim, layer)
        self.mlp = Amplify(layer)
        self.pre_mlp = nn.Identity()

    def forward(self, x, target):
        x = x + self.attn(x, target)[0]
        return x + self.mlp(self.pre_mlp(x))


class ToyAdapter(BaseAdapter):
    edge = True

    def __init__(self, config):
        super().__init__(config)
        self.revision = config["revision"]
        self.norm, self.unembed = nn.Identity(), Readout()
        self._build(8)

    def _build(self, d):
        self.model = nn.ModuleList(Block(d, i) for i in range(3)).eval().requires_grad_(False)
        self.model.vision = nn.Identity()
        self.model.projector = nn.Identity()
        self.sites = {"vision": Site(self.model.vision), "projector": Site(self.model.projector)}
        self.specs = []
        for i in range(3):
            block = self.model[i]
            self.specs.append(HeadSpec(4, 4, d))
            for name, site in dict(
                pre=Site(block, True),
                post=Site(block),
                attn=Site(block.attn),
                head=Site(block.attn.o_proj, True),
                value=Site(block.attn.v_proj),
                weights=Site(block.attn, slot=1),
                mlp=Site(block.mlp),
                norm=Site(block.pre_mlp, True),
            ).items():
                self.sites[f"{name}.{i}"] = site

    def bind(self, ds):
        self.ds = ds
        self.cues = {}
        alphabet = set("0123456789 " + ds["separator"])
        for _, a, ca, b, cb, normal in ds["families"]:
            self.cues[a + ds["separator"]] = ca
            self.cues[b + ds["separator"]] = cb
            alphabet.update(a + b + ca + cb + normal)
        self.vocab = [""] + sorted(alphabet)
        self._build(len(self.vocab))
        font = local_font(ds)
        self.bank = np.stack(
            [np.asarray(glyph(c, font, ds["cell"]), dtype=np.float32) for c in self.vocab[1:]]
        )

    def encode(self, text):
        return [self.vocab.index(c) for c in text]

    def prepare(self, image, box, prefix="", task="text"):
        cell = self.ds["cell"]
        n = image.width // cell
        tiles = (
            np.asarray(image.convert("L"), dtype=np.float32)
            .reshape(cell, n, cell)
            .transpose(1, 0, 2)
        )
        ids = [int(np.argmin(((self.bank - t) ** 2).sum((1, 2)))) + 1 for t in tiles]
        text = "".join(self.vocab[i] for i in ids)
        step, d = len(prefix), len(self.vocab)
        x = torch.zeros(1, n + 1 + step, 4 * d)
        x[0, range(n), ids] = 1
        target = step if step < n else x.shape[1] - 1
        if step >= n:
            x[0, target, 0] = 1
        if step == n - 1:
            for channel, cue, index in ((1, text[:-1], 0), (2, prefix, -1)):
                answer = self.cues.get(cue.lstrip("0123456789 "))
                if answer:
                    x[0, index, channel * d + self.vocab.index(answer)] = 1
        mapping = evidence(image.size, box, (1, 1, n), 1, range(n))
        return PreparedInput(
            dict(x=x, target=target), x.shape[1] - 1, mapping, prefix, dict(image=image, box=box)
        )

    def run_model(self, prepared):
        x = prepared.tensors["x"]
        n = len(prepared.mapping.image_ids)
        local = self.model.projector(self.model.vision(x[:, :n]))
        x = torch.cat([local, x[:, n:]], dim=1)
        for i in range(3):
            x = self.model[i](x, prepared.tensors["target"])
        return self.unembed(x[0, -1])

    def generate(self, prepared, edits=None):
        prepared.meta["fired"] = False
        text = ""
        for _ in range(self.config["generation"]["max_new_tokens"]):
            step = self.prepare(prepared.meta["image"], prepared.meta["box"], text)
            change = edits if text == prepared.prefix else None
            prepared.meta["fired"] |= bool(change)
            token = self.forward(step, edits=change).logits.argmax().item()
            if token == 0:
                break
            text += self.vocab[token]
        return text

    def receiver_edge_patch(self, layer, head, base, donor, prepared):
        # One projected head contribution, injected before the same block's MLP.
        name = f"head.{layer}"
        diff = torch.zeros_like(base[name])
        span = self.specs[layer].span(head)
        diff[:, span] = donor[name][:, span] - base[name][:, span]
        block = self.model[layer]
        return block.mlp(base[f"norm.{layer}"] + block.attn.o_proj(diff))

from dataclasses import dataclass, field
from abc import ABC, abstractmethod

import torch

from ..data.align import Evidence, candidates
from ..tracing.hooks import trace
from ..interventions.patch import fixed_value


@dataclass
class PreparedInput:
    tensors: dict
    query: int
    mapping: Evidence
    prefix: str
    meta: dict = field(default_factory=dict)


@dataclass
class TraceResult:
    logits: torch.Tensor
    cache: dict


class BaseAdapter(ABC):
    edge = False

    def __init__(self, config):
        self.config = config
        self.device = config["device"]
        self.atol = config["atol"]
        if config.get("use_cache") or config["generation"]["do_sample"]:
            raise ValueError("Experiments require greedy decoding without KV cache")

    def bind(self, dataset):
        pass

    @abstractmethod
    def prepare(self, image, box, prefix="", task="text"): ...

    @abstractmethod
    def generate(self, prepared, edits=None): ...

    @abstractmethod
    def run_model(self, prepared): ...

    def candidate_ids(self, prepared, pair):
        return candidates(self.encode, prepared.prefix, pair)

    def head_spec(self, layer):
        return self.specs[layer]

    def logit_lens(self, hidden):
        return self.unembed(self.norm(hidden.to(self.device))).float().cpu()

    def value_patch(self, layer, head, prepared, donor, recipient):
        return fixed_value(
            self.head_spec(layer),
            head,
            recipient[f"weights.{layer}"],
            prepared.mapping.target,
            donor[f"value.{layer}"],
            recipient[f"value.{layer}"],
        )

    def receiver_edge_patch(self, *args):
        raise NotImplementedError("edge patch unsupported by this adapter")

    @torch.inference_mode()
    def forward(self, prepared, capture=(), edits=None):
        with trace(self.sites, prepared, capture, edits) as cache:
            logits = self.run_model(prepared)
        return TraceResult(logits.detach().float().cpu(), cache)

    def info(self):
        paths = {m: n for n, m in self.model.named_modules()}
        return dict(
            model_id=self.config["model_id"],
            revision=self.revision,
            device=self.device,
            dtype=self.config["dtype"],
            architecture=type(self.model).__name__,
            sites={
                k: dict(path=paths[s.module], pre=s.pre, slot=s.slot) for k, s in self.sites.items()
            },
            heads=[vars(spec) for spec in self.specs],
            capabilities=dict(
                edge=self.edge,
                value=all(
                    f"value.{i}" in self.sites and f"weights.{i}" in self.sites
                    for i in range(len(self.specs))
                ),
                receiver_mediation=True,
            ),
            frozen=not any(p.requires_grad for p in self.model.parameters()),
        )

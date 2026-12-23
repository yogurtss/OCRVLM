from dataclasses import dataclass
from torch import nn


@dataclass(frozen=True)
class Site:
    module: nn.Module
    pre: bool = False
    slot: int = 0


@dataclass(frozen=True)
class HeadSpec:
    count: int
    kv_count: int
    dim: int

    def kv(self, head):
        if self.count % self.kv_count or not 0 <= head < self.count:
            raise ValueError("Invalid GQA dimensions or head index")
        return head // (self.count // self.kv_count)

    def span(self, head):
        self.kv(head)
        return slice(head * self.dim, (head + 1) * self.dim)

"""Visual-Certainty Gated Dual-Pathway Adapter (VC-Gate).

Decouples the frozen base model (prior-rich pathway for normal & degraded/blurry OCR)
from a high-capacity late-layer LoRA residual branch (faithful pathway for sharp visual-vs-prior
conflicts) via lightweight token-level gates driven by intermediate visual representations:

    h_l' = h_l^base + g_t(h_ref, h_ref - h_prev) * Delta_h_l^faith

Features:
  - Hierarchical two-stage gating (mid-layer gate at L_mid_ref, late-layer gate at L_late_ref),
    each a tiny 2-layer MLP (~131K params, <0.03% of a 0.9B VLM).
  - Single-pass compatible with both teacher-forced training [B, T, H] and cached greedy
    decoding [B, 1, H] (use_cache=True), with zero extra ViT or decoder forward passes.
  - Test-time continuous controllability via `tau` (tau=0.0 -> exact frozen base,
    tau=1.0 -> auto visual-certainty mode, tau>1.0 -> stronger faithful bias, or hard override).
  - Clean hook lifecycle with explicit `remove()` for `finally:` cleanup.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn


class TokenGateMLP(nn.Module):
    """Lightweight token-level gate mapping [h_curr, h_curr - h_prev] -> scalar logit."""

    def __init__(self, hidden_size: int, bottleneck: int = 64):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.bottleneck = int(bottleneck)
        self.norm_curr = nn.LayerNorm(hidden_size)
        self.norm_delta = nn.LayerNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size * 2, bottleneck)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(bottleneck, 1)
        # Initialize bias to 0.0 (initial gate ~0.5) so both LoRA and gate receive clean gradients at step 0.
        nn.init.zeros_(self.fc2.bias)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.02)

    def forward(self, h_curr: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        hc = self.norm_curr(h_curr.float())
        hd = self.norm_delta((h_curr - h_prev).float())
        feat = torch.cat([hc, hd], dim=-1)
        return self.fc2(self.act(self.fc1(feat)))  # [B, T, 1] in float32


def _locate_lm_layers(model: nn.Module) -> nn.ModuleList:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(base, "model") and hasattr(base.model, "language_model"):
        return base.model.language_model.layers
    if hasattr(base, "model") and hasattr(base.model, "layers"):
        return base.model.layers
    if hasattr(base, "layers"):
        return base.layers
    raise RuntimeError("Could not locate decoder layers for VCGateController")


def resolve_vcgate_stages(arch: str, attn_layers: list[int]) -> list[dict]:
    """Return hierarchical gate stage specs: each stage reads (prev_layer, ref_layer) and gates target_layers."""
    hi = max(attn_layers)
    if arch == "paddle" and hi == 17:
        return [
            {"name": "mid", "prev_layer": 6, "ref_layer": 7, "target_layers": [8, 9, 10, 11, 12]},
            {"name": "late", "prev_layer": 11, "ref_layer": 12, "target_layers": [13, 14, 15, 16, 17]},
        ]
    if arch == "ovis":
        return [
            {"name": "mid", "prev_layer": 9, "ref_layer": 10, "target_layers": [11, 15]},
            {"name": "late", "prev_layer": 17, "ref_layer": 18, "target_layers": [19, 21, 23]},
        ]
    if arch == "oxr" and hi == 27:
        return [
            {"name": "mid", "prev_layer": 11, "ref_layer": 12, "target_layers": list(range(13, 20))},
            {"name": "late", "prev_layer": 18, "ref_layer": 19, "target_layers": list(range(20, 28))},
        ]
    # Generic fallback for arbitrary Transformer depths
    n = hi + 1
    mid_ref = max(1, int(round(0.40 * n)) - 1)
    late_ref = max(mid_ref + 2, int(round(0.68 * n)) - 1)
    return [
        {"name": "mid", "prev_layer": mid_ref - 1, "ref_layer": mid_ref, "target_layers": list(range(mid_ref + 1, late_ref + 1))},
        {"name": "late", "prev_layer": late_ref - 1, "ref_layer": late_ref, "target_layers": list(range(late_ref + 1, n))},
    ]


class VCGateController(nn.Module):
    """Manages hierarchical token-level visual-certainty gates hooked onto PEFT LoRA modules."""

    def __init__(
        self,
        hidden_size: int,
        stages: list[dict],
        bottleneck: int = 64,
        tau: float = 1.0,
        hard_override: float | None = None,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.stages = stages
        self.bottleneck = int(bottleneck)
        self.tau = float(tau)
        self.hard_override = hard_override

        self.gates = nn.ModuleDict(
            {st["name"]: TokenGateMLP(hidden_size, bottleneck=bottleneck) for st in stages}
        )
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._state: dict[str, dict[str, torch.Tensor | None]] = {
            st["name"]: {"prev": None, "logit": None, "gate": None} for st in stages
        }
        self._layer_to_stage: dict[int, str] = {}
        for st in stages:
            for li in st["target_layers"]:
                self._layer_to_stage[int(li)] = st["name"]
        self.enabled: bool = True

    def clear_state(self):
        for st in self._state.values():
            st["prev"] = None
            st["logit"] = None
            st["gate"] = None

    def get_gate_outputs(self) -> dict[str, dict[str, torch.Tensor | None]]:
        return {k: {"logit": v["logit"], "gate": v["gate"]} for k, v in self._state.items()}

    def attach(self, model: nn.Module) -> int:
        """Attach layer feature capture hooks and LoRA delta scaling hooks. Returns hooked LoRA count."""
        self.remove()
        layers = _locate_lm_layers(model)

        # 1. Capture hidden states at prev_layer and compute gate at ref_layer
        for st in self.stages:
            sname = st["name"]
            prev_idx = int(st["prev_layer"])
            ref_idx = int(st["ref_layer"])

            def _make_prev_hook(name: str):
                def _hook(_mod, _inp, out):
                    if not self.enabled:
                        return
                    h = out[0] if isinstance(out, tuple) else out
                    self._state[name]["prev"] = h.detach()

                return _hook

            def _make_ref_hook(name: str):
                def _hook(_mod, _inp, out):
                    if not self.enabled:
                        return
                    h = out[0] if isinstance(out, tuple) else out
                    prev = self._state[name]["prev"]
                    if prev is None or prev.shape != h.shape:
                        prev = torch.zeros_like(h)
                    # Detach base hidden state when computing gate features so gate only reads visual state
                    # (prevents gate loss from corrupting frozen/earlier hidden representations).
                    logit = self.gates[name](h.detach(), prev.detach())
                    self._state[name]["logit"] = logit
                    if self.hard_override is not None:
                        g = torch.full_like(logit, float(self.hard_override))
                    else:
                        g = (torch.sigmoid(logit) * self.tau).clamp(0.0, 1.0)
                    self._state[name]["gate"] = g
                    self._state[name]["prev"] = None

                return _hook

            self._handles.append(layers[prev_idx].register_forward_hook(_make_prev_hook(sname)))
            self._handles.append(layers[ref_idx].register_forward_hook(_make_ref_hook(sname)))

        # 2. Scale each PEFT LoRA module's lora_B["default"] output by its stage gate g_t
        hooked_lora = 0
        for name, mod in model.named_modules():
            if not hasattr(mod, "lora_B"):
                continue
            m = re.search(r"layers\.(\d+)\.", name)
            if not m:
                continue
            li = int(m.group(1))
            sname = self._layer_to_stage.get(li)
            if sname is None:
                continue
            lora_b_dict = getattr(mod, "lora_B", None)
            if not isinstance(lora_b_dict, nn.ModuleDict) or "default" not in lora_b_dict:
                continue
            lora_b = lora_b_dict["default"]

            def _make_scale_hook(stage_name: str):
                def _hook(_m, _inp, out):
                    if not self.enabled:
                        return out
                    g = self._state[stage_name]["gate"]
                    if g is None:
                        return out
                    if g.shape[:2] != out.shape[:2]:
                        return out
                    return out * g.to(device=out.device, dtype=out.dtype)

                return _hook

            self._handles.append(lora_b.register_forward_hook(_make_scale_hook(sname)))
            hooked_lora += 1

        if hooked_lora == 0:
            self.remove()
            raise RuntimeError("VCGateController found 0 PEFT lora_B modules to gate.")
        return hooked_lora

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self.clear_state()

    def save_pretrained(self, adapter_dir: Path):
        adapter_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "hidden_size": self.hidden_size,
            "bottleneck": self.bottleneck,
            "stages": self.stages,
            "tau": self.tau,
        }
        torch.save(
            {"meta": meta, "state_dict": {k: v.cpu() for k, v in self.state_dict().items()}},
            adapter_dir / "vc_gate.pt",
        )
        (adapter_dir / "vc_gate_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def from_pretrained(
        cls,
        adapter_dir: Path,
        device: str | torch.device = "cpu",
        tau: float | None = None,
        hard_override: float | None = None,
    ) -> "VCGateController":
        ckpt = torch.load(adapter_dir / "vc_gate.pt", map_location="cpu", weights_only=True)
        meta = ckpt["meta"]
        ctrl = cls(
            hidden_size=meta["hidden_size"],
            stages=meta["stages"],
            bottleneck=meta["bottleneck"],
            tau=meta.get("tau", 1.0) if tau is None else tau,
            hard_override=hard_override,
        )
        ctrl.load_state_dict(ckpt["state_dict"])
        ctrl.to(device).eval().requires_grad_(False)
        return ctrl

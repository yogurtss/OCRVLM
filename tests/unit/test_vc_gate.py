"""Unit tests for VCGateController dynamic gated dual-pathway adapter."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import torch
import torch.nn as nn

from ocr_mech.interventions.vc_gate import VCGateController, resolve_vcgate_stages


class _ToyLoraLinear(nn.Module):
    """Minimal PEFT-like linear exposing base_layer + lora_A/lora_B['default']."""

    def __init__(self, d: int, r: int = 4):
        super().__init__()
        self.base_layer = nn.Linear(d, d, bias=False)
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d, bias=False)})
        nn.init.normal_(self.lora_B["default"].weight, std=0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_layer(x) + self.lora_B["default"](self.lora_A["default"](x))


class _ToyLayer(nn.Module):
    def __init__(self, d: int, with_lora: bool):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.o_proj = _ToyLoraLinear(d) if with_lora else nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.1 * self.self_attn.o_proj(x)


class _ToyDecoder(nn.Module):
    def __init__(self, n_layers: int = 18, d: int = 16):
        super().__init__()
        self.layers = nn.ModuleList([_ToyLayer(d, with_lora=(i >= 8)) for i in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for lyr in self.layers:
            x = lyr(x)
        return x


def test_vcgate_exact_base_equivalence_at_tau_zero_and_grad_flow(tmp_path):
    torch.manual_seed(0)
    d = 16
    model = _ToyDecoder(n_layers=18, d=d)
    x = torch.randn(1, 5, d)

    # Exact base output when lora_B is zeroed (or gate tau == 0)
    stages = resolve_vcgate_stages("paddle", list(range(18)))
    ctrl = VCGateController(hidden_size=d, stages=stages, bottleneck=8, tau=0.0)
    n_hooked = ctrl.attach(model)
    assert n_hooked == 10  # layers 8..17

    try:
        out_tau0 = model(x)
        # Verify tau=0 matches pure base_layer pass bit-for-bit
        with torch.no_grad():
            h = x
            for lyr in model.layers:
                proj = lyr.self_attn.o_proj
                h = h + 0.1 * (proj.base_layer(h) if hasattr(proj, "base_layer") else proj(h))
        assert torch.allclose(out_tau0, h, atol=1e-6)

        # With tau=1.0, output differs from base and gradients flow into BOTH gate MLP and LoRA weights
        ctrl.tau = 1.0
        out_tau1 = model(x)
        assert not torch.allclose(out_tau1, out_tau0)

        outs = ctrl.get_gate_outputs()
        assert set(outs.keys()) == {"mid", "late"}
        assert outs["mid"]["gate"].shape == (1, 5, 1)
        assert outs["late"]["gate"].shape == (1, 5, 1)

        loss = out_tau1.pow(2).mean() + outs["late"]["logit"].pow(2).mean()
        loss.backward()
        assert ctrl.gates["mid"].fc2.weight.grad is not None
        assert ctrl.gates["late"].fc2.weight.grad is not None
        assert model.layers[13].self_attn.o_proj.lora_B["default"].weight.grad is not None

        # Save & reload round-trip preserves exact gate outputs
        ctrl.save_pretrained(tmp_path)
        ctrl2 = VCGateController.from_pretrained(tmp_path, tau=1.0)
        ctrl.remove()
        ctrl2.attach(model)
        try:
            with torch.no_grad():
                out_reload = model(x)
            assert torch.allclose(out_reload, out_tau1, atol=1e-6)
        finally:
            ctrl2.remove()
    finally:
        ctrl.remove()

    # Verify hook cleanup leaves zero lingering forward hooks
    for lyr in model.layers:
        assert len(lyr._forward_hooks) == 0


def test_compute_vcgate_loss_separates_conflict_and_normal_tokens():
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "track1_train_eval.py"
    spec = importlib.util.spec_from_file_location("track1_train_eval", script_path)
    m = importlib.util.module_from_spec(spec)
    sys.modules["track1_train_eval"] = m
    spec.loader.exec_module(m)

    # prompt_len=2, full_len=5 -> response slice [1:4] has 3 tokens
    z = torch.zeros((1, 5, 1), requires_grad=True)
    alpha = torch.tensor([0.9, 0.01, 0.02])  # token 0 conflict, tokens 1-2 normal
    loss, info = m.compute_vcgate_loss({"late": {"logit": z, "gate": torch.sigmoid(z)}}, prompt_len=2, alpha=alpha, is_kl_only=False)
    loss.backward()
    # Gradient must push conflict token (idx 1) UP (neg grad) and normal tokens (idx 2,3) DOWN (pos grad)
    assert z.grad[0, 1, 0].item() < 0.0
    assert z.grad[0, 2, 0].item() > 0.0
    assert z.grad[0, 3, 0].item() > 0.0
    assert 0.49 < info["g_pos"] < 0.51 and 0.49 < info["g_neg"] < 0.51

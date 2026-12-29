"""Read the independent attention heads and MLP writes into the residual stream."""

from contextlib import contextmanager

import torch


@contextmanager
def observe_writes(lm, positions):
    """Observe answer positions only, without changing the causal computation."""
    values = {"attn": [], "mlp": []}
    hooks = []

    def select(x):
        if positions is None:
            return x[:, -1]
        return x[positions]

    def attention(module, args):
        values["attn"].append(select(args[0]))

    def mlp(module, args, output):
        values["mlp"].append(select(output))

    def before_norm(module, args):
        values["residual"] = select(args[0])

    try:
        for layer in lm.layers:
            hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(attention))
            hooks.append(layer.mlp.register_forward_hook(mlp))
        hooks.append(lm.norm.register_forward_pre_hook(before_norm))
        yield values
    finally:
        for hook in hooks:
            hook.remove()


def readout_features(ctx, values, ids):
    """Project each write onto candidate directions in the frozen final RMSNorm frame."""
    norm = ctx.lm.norm
    inverse = (values["residual"].float().square().mean(-1) + norm.variance_epsilon).rsqrt()
    rows = ctx.head.weight[ids] * norm.weight
    features = []
    for block, a, m in zip(ctx.lm.layers, values["attn"], values["mlp"], strict=True):
        attn = block.self_attn
        contribution = rows @ attn.o_proj.weight
        projected = (contribution.float() * a[:, None].float()).unflatten(-1, (attn.num_heads, attn.head_dim))
        ffn = (rows.float() * m[:, None].float()).sum(-1, keepdim=True)
        features.append(torch.cat([projected.sum(-1), ffn], dim=-1))
    return torch.stack(features, dim=-2) * inverse[:, None, None, None]


def readout_delta(ctx, values, ids, weights):
    """Direct implementation for inference. Never alter the source history or KV cache."""
    norm = ctx.lm.norm
    h = values["residual"].float()
    inverse = (h.square().mean(-1) + norm.variance_epsilon).rsqrt()
    correction = torch.zeros_like(h)
    for block, a, m, w in zip(ctx.lm.layers, values["attn"], values["mlp"], weights, strict=True):
        attn = block.self_attn
        gated = a.unflatten(-1, (attn.num_heads, attn.head_dim)) * w[:-1, None]
        correction.add_(attn.o_proj(gated.flatten(-2).to(a.dtype)).float())
        correction.add_(m.float() * w[-1])
    direction = (ctx.head.weight[ids] * norm.weight).float()
    return (direction * correction[:, None]).sum(-1) * inverse[:, None]

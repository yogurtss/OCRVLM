"""Counterfactual termination score at the same decoded region prefix on any image grid."""

import math

import torch

from ..interventions.spatial_contrast import resolve_eos_ids
from ..interventions.view_replay import Reading
from .stop_probe import stop_odds


@torch.inference_mode()
def region_stop(adapter, batch, history):
    """Retain native multimodal prompt positions and extend by the original token history."""
    if not history:
        raise ValueError("Missing prefix")
    view = Reading(adapter, batch)
    ids = torch.tensor([history], dtype=torch.long, device=view.emb.device)
    emb = torch.cat([view.emb, view.lm.embed_tokens(ids)], dim=1)
    offset = torch.arange(1, len(history) + 1, device=ids.device, dtype=view.pos.dtype)
    positions = torch.cat([view.pos, view.pos[..., -1:] + offset], dim=-1)
    state = view.lm(
        inputs_embeds=emb,
        position_ids=positions,
        attention_mask=ids.new_ones(emb.shape[:2]),
        use_cache=False,
    ).last_hidden_state[0, -1]
    logits = view.head(state).float()
    eos = resolve_eos_ids(adapter.model, adapter.tok)
    odds = float(stop_odds(logits, eos))
    if not math.isfinite(odds):
        raise ValueError("Non-finite stopping odds")
    return dict(stop=odds, greedy_stop=int(logits.argmax()) in eos, grid=list(view.grid))

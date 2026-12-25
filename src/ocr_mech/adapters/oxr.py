"""OXR-1.0 from an explicitly selected trusted local checkpoint."""

import importlib.util
import sys
import types
from types import SimpleNamespace

import torch
from transformers import AutoModel, GenerationConfig


def load_oxr(path, device="cuda:0", dtype=torch.bfloat16):
    p = str(path)
    pkg = types.ModuleType("oxr_local")
    pkg.__path__ = [p]
    sys.modules["oxr_local"] = pkg
    for modname in ("configuration_oxr", "modeling_oxr"):
        spec = importlib.util.spec_from_file_location(f"oxr_local.{modname}", f"{p}/{modname}.py")
        m = importlib.util.module_from_spec(spec)
        sys.modules[f"oxr_local.{modname}"] = m
        spec.loader.exec_module(m)
    from oxr_local.configuration_oxr import OXRConfig, Siglip2NavitConfig
    from oxr_local.modeling_oxr import OXR, Siglip2NavitModel

    AutoModel.register(Siglip2NavitConfig, Siglip2NavitModel, exist_ok=True)
    cfg = OXRConfig.from_pretrained(p, local_files_only=True)
    model = (
        OXR.from_pretrained(p, config=cfg, local_files_only=True, dtype=dtype)
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    # Fix Transformers v5 non-persistent buffer init
    model.indicator_token_indices.copy_(
        torch.arange(cfg.visual_vocab_size - 4, cfg.visual_vocab_size, device=device)
    )
    model.llm.config.use_cache = True
    return model


class OXRDecoder:
    """Expose Qwen3 positions and the post-merge image grid to the shared decoder."""

    def __init__(self, path, device, dtype):
        self.oxr = load_oxr(path, device, dtype)
        self.device = device
        self.dtype = dtype
        self.tokenizer = self.oxr.text_tokenizer
        self.model = SimpleNamespace(language_model=self.oxr.llm.model)
        self.config = SimpleNamespace(image_token_id=-300)
        self.generation_config = GenerationConfig.from_pretrained(path, local_files_only=True)
        self.merge_size = self.oxr.visual_tokenizer.vit.config.hidden_stride

    def get_output_embeddings(self):
        return self.oxr.llm.get_output_embeddings()

    def prepare(self, image):
        messages = [
            dict(
                role="user",
                content=[
                    dict(type="image", image=image),
                    dict(type="text", text="Convert the document to markdown."),
                ],
            )
        ]
        ids, pixels, grid = self.oxr.preprocess_inputs(messages)
        ids = ids.to(self.device)
        return dict(
            input_ids=ids,
            pixel_values=pixels.to(self.device, self.dtype),
            image_grid_thw=grid.to(self.device),
            attention_mask=torch.ones_like(ids),
        )

    def __call__(self, input_ids, pixel_values, image_grid_thw, **kwargs):
        emb = self.oxr.merge_multimodal(input_ids, pixel_values, image_grid_thw)
        pos = torch.arange(emb.size(1), device=emb.device).unsqueeze(0)
        return self.model.language_model(inputs_embeds=emb, position_ids=pos, **kwargs)

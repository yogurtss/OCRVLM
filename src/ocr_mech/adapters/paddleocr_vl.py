"""Native Transformers PaddleOCR-VL, single unpadded image, eager attention."""

import inspect
from pathlib import Path

import torch
import torch.nn.functional as F

from .base import BaseAdapter, PreparedInput, TraceResult
from ..data.align import evidence
from ..tracing.hooks import trace
from ..tracing.sites import Site, HeadSpec
from ..interventions.patch import same_logits


class PaddleOCRVLAdapter(BaseAdapter):
    edge = True

    def __init__(self, config):
        from transformers import AutoProcessor, AutoModelForImageTextToText

        super().__init__(config)
        if config["attn_implementation"] != "eager":
            raise NotImplementedError("Head and value interventions require eager attention")
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Check GPU access and torch build.")
        location = config["model_id"]
        options = {k: config[k] for k in ("revision", "local_files_only", "trust_remote_code")}
        self.processor = AutoProcessor.from_pretrained(location, **options)
        self.model = (
            AutoModelForImageTextToText.from_pretrained(
                location,
                **options,
                dtype=getattr(torch, config["dtype"]),
                attn_implementation="eager",
            )
            .to(self.device)
            .eval()
            .requires_grad_(False)
        )
        self.revision = getattr(self.model.config, "_commit_hash", None) or config["revision"]
        if Path(location).is_dir():
            from hashlib import file_digest

            parts = []
            for file in sorted(Path(location).glob("*.safetensors")):
                with file.open("rb") as f:
                    parts.append(file_digest(f, "sha256").hexdigest())
            if parts:
                self.revision = "sha256:" + "+".join(parts)
        self.discover()

    def discover(self):
        if self.model.config.model_type != "paddleocr_vl":
            raise NotImplementedError("Expected native paddleocr_vl architecture")
        body = self.model.model
        self.decoder = body.language_model
        self.norm, self.unembed = self.decoder.norm, self.model.get_output_embeddings()
        self.sites = {
            "vision": Site(body.visual.vision_model.post_layernorm),
            "projector": Site(body.projector),
        }
        layers = body.visual.vision_model.encoder.layers
        for i in (0, len(layers) // 2):
            self.sites[f"vision.{i}"] = Site(layers[i])
        self.specs = []
        for i, layer in enumerate(self.decoder.layers):
            attn = layer.self_attn
            spec = HeadSpec(attn.num_heads, attn.num_key_value_heads, attn.head_dim)
            if (
                attn.config._attn_implementation != "eager"
                or spec.count % spec.kv_count
                or attn.num_key_value_groups != spec.count // spec.kv_count
                or attn.o_proj.in_features != spec.count * spec.dim
                or attn.v_proj.out_features != spec.kv_count * spec.dim
            ):
                raise NotImplementedError(f"Unverified attention layout at layer {i}")
            self.specs.append(spec)
            for name, site in dict(
                pre=Site(layer, True),
                post=Site(layer),
                attn=Site(attn),
                head=Site(attn.o_proj, True),
                query=Site(attn.q_proj),
                key=Site(attn.k_proj),
                value=Site(attn.v_proj),
                weights=Site(attn, slot=1),
                mlp=Site(layer.mlp),
                norm=Site(layer.post_attention_layernorm, True),
            ).items():
                self.sites[f"{name}.{i}"] = site
        self.merge = self.model.config.vision_config.spatial_merge_size
        image = self.processor.image_processor
        if (
            image.merge_size != self.merge
            or image.patch_size != self.model.config.vision_config.patch_size
        ):
            raise ValueError("Processor and model disagree on patch layout")

    def info(self):
        return dict(
            super().info(),
            processor=type(self.processor).__name__,
            tokenizer=type(self.processor.tokenizer).__name__,
            forward=str(inspect.signature(self.model.forward)),
            merge=self.merge,
            kernel=self.decoder.config._attn_implementation,
        )

    def encode(self, text):
        return self.processor.tokenizer.encode(text, add_special_tokens=False)

    def prepare(self, image, box, prefix="", task="text"):
        prompts = self.config["prompts"]
        if task not in prompts:
            raise ValueError(f"Unsupported task {task!r}; expected one of {sorted(prompts)}")
        messages = [
            dict(
                role="user",
                content=[
                    dict(type="image", image=image.convert("RGB")),
                    dict(type="text", text=prompts[task]),
                ],
            )
        ]
        size = dict(
            self.processor.image_processor.size, longest_edge=self.config["image"]["max_pixels"]
        )
        batch = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"images_kwargs": {"size": size}},
        )
        ids = batch["input_ids"][0]
        image_ids = (ids == self.model.config.image_token_id).nonzero().flatten().tolist()
        mapping = evidence(
            image.size, box, batch["image_grid_thw"][0].tolist(), self.merge, image_ids
        )
        if (
            "mm_token_type_ids" not in batch
            or not batch["attention_mask"].all()
            or "position_ids" in batch
        ):
            raise NotImplementedError(
                "Expected unpadded inputs with automatic multimodal positions"
            )
        prompt = len(ids)
        tensors = dict(batch.to(self.device))
        if prefix:
            tail = torch.tensor([self.encode(prefix)], device=self.device, dtype=ids.dtype)
            for key, extra in (
                ("input_ids", tail),
                ("attention_mask", torch.ones_like(tail)),
                ("mm_token_type_ids", torch.zeros_like(tail)),
            ):
                tensors[key] = torch.cat((tensors[key], extra.to(tensors[key])), dim=1)
        return PreparedInput(
            tensors,
            tensors["input_ids"].size(1) - 1,
            mapping,
            prefix,
            dict(prompt=prompt, task=task),
        )

    def append_ids(self, prepared, ids):
        """Replay a recorded token prefix without re-tokenizing a decoded string."""
        if prepared.query + 1 != prepared.meta["prompt"]:
            raise ValueError("Expected prompt-only input")
        args = prepared.tensors.copy()
        tail = args["input_ids"].new_tensor([ids])
        args["input_ids"] = torch.cat((args["input_ids"], tail), dim=1)
        args["attention_mask"] = torch.ones_like(args["input_ids"])
        args["mm_token_type_ids"] = F.pad(args["mm_token_type_ids"], (0, len(ids)))
        return PreparedInput(
            args,
            prepared.query + len(ids),
            prepared.mapping,
            self.processor.decode(ids),
            dict(prompt=prepared.meta["prompt"], task=prepared.meta.get("task", "text")),
        )

    def text_only(self, prepared, task=None):
        task = task or prepared.meta.get("task", "text")
        messages = [
            dict(role="user", content=[dict(type="text", text=self.config["prompts"][task])])
        ]
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        tail = prepared.tensors["input_ids"][:, prepared.meta["prompt"] :]
        ids = torch.cat([tail.new_tensor([self.encode(prompt)]), tail], dim=1)
        # Use ordinary positions even if an earlier image forward cached mRoPE deltas.
        pos = torch.arange(ids.size(1), device=ids.device).view(1, 1, -1).expand(3, 1, -1)
        return (
            self.model(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                position_ids=pos,
                use_cache=False,
                logits_to_keep=1,
            )
            .logits[0, -1]
            .float()
            .cpu()
        )

    def run_model(self, prepared):
        return self.model(**prepared.tensors, use_cache=False, logits_to_keep=1).logits[0, -1]

    @torch.inference_mode()
    def forward(self, prepared, capture=(), edits=None):
        # Reuse only an unmodified decoder input, including the model's own mRoPE positions.
        visual = any(k.startswith(("vision", "projector")) for k in (*capture, *(edits or {})))
        if visual:
            return super().forward(prepared, capture, edits)
        if "decoder" not in prepared.meta:

            def remember(module, args, kwargs):
                prepared.meta["decoder"] = kwargs.copy()

            handle = self.decoder.register_forward_pre_hook(remember, with_kwargs=True)
            try:
                original = self.run_model(prepared)
            finally:
                handle.remove()
            same_logits(original, self.replay(prepared), self.atol)
        with trace(self.sites, prepared, capture, edits) as cache:
            logits = self.replay(prepared)
        return TraceResult(logits.float().cpu(), cache)

    def replay(self, prepared):
        out = self.decoder(**prepared.meta["decoder"])
        return self.unembed(out.last_hidden_state[:, -1:])[0, 0]

    @torch.inference_mode()
    def generate(self, prepared, edits=None, max_new_tokens=None):
        if edits:
            return self.target_rollout(prepared, edits, max_new_tokens=max_new_tokens)
        if prepared.prefix:
            raise ValueError("Free generation starts at the prompt")
        gen = dict(self.config["generation"])
        if max_new_tokens is not None:
            gen["max_new_tokens"] = max_new_tokens
        out = self.model.generate(
            **prepared.tensors,
            **gen,
            use_cache=False,
            return_dict_in_generate=True,
            output_logits=True,
        )
        same_logits(out.logits[0][0].float(), self.run_model(prepared).float(), self.atol)
        ids = out.sequences[0, prepared.meta["prompt"] :].tolist()
        eos = self.model.generation_config.eos_token_id
        ended = ids[-1] in (eos if isinstance(eos, list) else [eos])
        prepared.meta.update(
            generated_ids=ids[:-1] if ended else ids,
            truncated=not ended and len(ids) >= gen["max_new_tokens"],
        )
        return self.processor.decode(ids, skip_special_tokens=True)

    def target_rollout(self, prepared, edits, max_new_tokens=None):
        # Greedy from the prompt. Conditional patch fires once on an exact token prefix.
        prepared.meta["fired"] = False
        inp = prepared.tensors
        start = prepared.meta["prompt"]
        tokens = inp["input_ids"][:, :start]
        limit = max_new_tokens or self.config["generation"]["max_new_tokens"]
        for _ in range(limit):
            args = inp.copy()
            args["input_ids"] = tokens
            args["attention_mask"] = torch.ones_like(tokens)
            types = inp["mm_token_type_ids"][:, :start]
            args["mm_token_type_ids"] = F.pad(types, (0, tokens.size(1) - start))
            step = PreparedInput(args, tokens.size(1) - 1, prepared.mapping, "")
            active = edits if torch.equal(tokens, inp["input_ids"]) else None
            prepared.meta["fired"] |= bool(active)
            logits = super().forward(step, edits=active).logits
            token = logits.argmax().item()
            if token == self.processor.tokenizer.eos_token_id:
                break
            tokens = F.pad(tokens, (0, 1), value=token)
        return self.processor.decode(tokens[0, start:], skip_special_tokens=True)

    def receiver_edge_patch(self, layer, head, base, donor, prepared):
        block = self.decoder.layers[layer]
        name = f"head.{layer}"
        span = self.head_spec(layer).span(head)
        delta = donor[name][:, span].float() - base[name][:, span].float()
        weight = block.self_attn.o_proj.weight[:, span]
        contribution = F.linear(delta.to(weight.device), weight.float())
        before = base[f"norm.{layer}"].to(weight.device)
        changed = (before.float() + contribution).to(before)
        # Keep the same GEMM shape as the original BF16 forward, including on sham runs.
        # Only the MLP norm input changes. The parallel residual bypass stays at baseline.
        receiver = f"mlp.{layer}"
        replay = self.forward(prepared, [receiver], {f"norm.{layer}": changed})
        return replay.cache[receiver]

"""Single-image preparation shared by frozen benchmark decoders."""

from pathlib import Path
from types import SimpleNamespace

import torch

from ..tracing.sites import HeadSpec, Site


class BenchmarkModel:
    def __init__(self, spec, runtime, device):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.device = device
        self.arch = spec["arch"]
        path = spec["path"]
        dtype = getattr(torch, runtime["dtype"])
        if self.arch == "oxr":
            from .oxr import OXRDecoder

            self.model = OXRDecoder(path, device, dtype)
            self.tok = self.model.tokenizer
            self.processor = self.tok
            self.merge = self.model.merge_size
            return

        options = dict(
            local_files_only=spec.get("local_files_only", False) or Path(path).exists(),
            trust_remote_code=False,
            revision=spec.get("revision"),
        )
        self.processor = AutoProcessor.from_pretrained(path, **options)
        self.tok = self.processor.tokenizer
        self.model = (
            AutoModelForImageTextToText.from_pretrained(
                path,
                **options,
                dtype=dtype,
                attn_implementation=runtime["attn_implementation"],
            )
            .to(device)
            .eval()
            .requires_grad_(False)
        )
        if "adapter" in spec:
            from peft import PeftModel

            wrapped = PeftModel.from_pretrained(
                self.model, spec["adapter"], is_trainable=False, local_files_only=True
            )
            self.model = wrapped.get_base_model()
            self.model.eval().requires_grad_(False)
        ip = self.processor.image_processor
        self.merge = getattr(ip, "merge_size", None)
        self.kwargs = {}
        self.prompts = {}
        if self.arch == "paddle":
            size = dict(ip.size, longest_edge=runtime["longest_edge"])
            self.kwargs = {"processor_kwargs": {"images_kwargs": {"size": size}}}
        elif self.arch == "ovis":
            for task, name, fallback in (
                ("text", "plain_ocr", "Extract all visible text faithfully without correction."),
                ("table", "document_markdown", "Convert the table into HTML format faithfully."),
                ("formula", "formula_recognition", "Convert the formula into LaTeX format."),
            ):
                file = Path(path) / "prompts" / f"{name}.txt"
                self.prompts[task] = (
                    file.read_text(encoding="utf8").strip() if file.exists() else fallback
                )
            self.prompts["document"] = self.prompts["table"]
        else:
            raise ValueError(self.arch)

    def prepare(self, image, record):
        if self.arch == "oxr":
            batch = self.model.prepare(image)
        else:
            task = record["task"]
            prompt = (
                self.prompts.get(task)
                or record.get("prompt")
                or {
                    "text": "OCR:",
                    "table": "Table Recognition:",
                    "formula": "Formula Recognition:",
                    "document": "OCR:",
                }[task]
            )
            messages = [
                dict(
                    role="user",
                    content=[
                        dict(type="image", image=image),
                        dict(type="text", text=prompt),
                    ],
                )
            ]
            batch = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                **self.kwargs,
            ).to(self.device)
        if self.merge:
            _, h, w = batch["image_grid_thw"][0].tolist()
            n = int((batch["input_ids"] == self.model.config.image_token_id).sum())
            if n != (h // self.merge) * (w // self.merge) or not n:
                raise ValueError(
                    f"Visual token/grid mismatch for {record['sample_id']}: {n}, {h}x{w}"
                )
        return batch

    def head_spec(self, layer):
        return self.specs[layer]

    def logit_lens(self, hidden):
        return self.model.get_output_embeddings()(
            self.model.model.language_model.norm(hidden)
        ).float()

    def generate_heads(self, batch, options, head_sets, limit):
        from ..experiments.mitigation import _generate_conflict_gated, _generate_constant

        self.specs, self.sites = [], {}
        for i, layer in enumerate(self.model.model.language_model.layers):
            attn = layer.self_attn
            spec = HeadSpec(attn.num_heads, attn.num_key_value_heads, attn.head_dim)
            if spec.count * spec.dim != attn.o_proj.in_features:
                raise ValueError(f"Unexpected projection at layer {i}")
            self.specs.append(spec)
            self.sites[f"post.{i}"] = Site(layer)
            self.sites[f"head.{i}"] = Site(attn.o_proj, True)
        prep = SimpleNamespace(tensors=batch, meta={"prompt": batch["input_ids"].size(1)})
        generate = _generate_conflict_gated if options.get("gated") else _generate_constant
        heads = head_sets[options["heads"]] if "heads" in options else []
        pred, n, triggers = generate(self, prep, heads, options.get("scale", 0.0), limit)
        return pred, n, {"triggers": triggers}

"""Unpadded Paddle inference on groups of equal-sized images."""

import torch
from torch.nn import functional as F
from transformers import AutoModelForImageTextToText, AutoProcessor


class ContextPaddle:
    def __init__(
        self, path=None, device="cuda", *, model=None, processor=None, longest_edge=1003520
    ):
        self.longest_edge = longest_edge
        if model is not None:
            self.bind(model, processor, device)
            return
        self.proc = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.model = (
            AutoModelForImageTextToText.from_pretrained(
                path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
            )
            .to(device)
            .eval()
            .requires_grad_(False)
        )
        self.bind(self.model, self.proc, device)

    def bind(self, model, processor, device):
        self.model = model
        self.proc = processor
        self.tok = processor.tokenizer
        self.lm = self.model.model.language_model
        self.head = self.model.get_output_embeddings()
        self.device = device
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos]) | {self.tok.eos_token_id}

    def prepare(self, images, task):
        prompt = {"formula": "Formula Recognition:", "text": "OCR:", "table": "Table Recognition:"}[
            task
        ]
        messages = [
            [
                dict(
                    role="user",
                    content=[dict(type="image", image=im), dict(type="text", text=prompt)],
                )
            ]
            for im in images
        ]
        size = dict(self.proc.image_processor.size, longest_edge=self.longest_edge)
        batch = self.proc.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"images_kwargs": {"size": size}},
        ).to(self.device)
        assert batch["attention_mask"].all() and len(batch["input_ids"]) == len(images)
        return batch

    def greedy(self, batch, limit=128):
        start = batch["input_ids"].size(1)
        output = self.model.generate(**batch, max_new_tokens=limit, do_sample=False, use_cache=True)
        for seq in output[:, start:].tolist():
            n = next((i for i, tok in enumerate(seq) if tok in self.eos), len(seq))
            yield dict(
                pred=self.proc.decode(seq[:n], skip_special_tokens=True),
                ids=seq[:n],
                truncated=n == limit,
            )

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def visual(self, batch):
        """Obtain unmodified prompt representations with native multimodal positions."""
        cap = {}

        def capture(module, args, kwargs):
            cap.update(emb=kwargs["inputs_embeds"], pos=kwargs["position_ids"])
            raise StopIteration

        hook = self.lm.register_forward_pre_hook(capture, with_kwargs=True)
        try:
            self.model(**batch, use_cache=False)
        except StopIteration:
            if not cap:
                raise
        finally:
            hook.remove()
        return cap["emb"], cap["pos"]

    def extend(self, visual, branches):
        emb, pos = visual
        n = len(emb)
        ids = torch.tensor(branches, device=emb.device).repeat_interleave(n, dim=0)
        embs = torch.cat([emb.repeat(len(branches), 1, 1), self.lm.embed_tokens(ids)], dim=1)
        offs = torch.arange(1, ids.size(1) + 1, device=pos.device, dtype=pos.dtype)
        chain = torch.cat([pos, pos[..., -1:] + offs], dim=-1)
        positions = torch.cat([chain] * len(branches), dim=chain.ndim - 2)
        return dict(
            inputs_embeds=embs, position_ids=positions, attention_mask=ids.new_ones(embs.shape[:2])
        )

    def forced(self, visual, tokens, start):
        """Log likelihood through the complete divergent suffix and first-step logits."""
        inp = self.extend(visual, [tokens[:-1]])
        hidden = self.lm(**inp, use_cache=False).last_hidden_state
        logits = self.head(hidden[:, start - len(tokens) :]).float()
        ids = torch.tensor(tokens[start:], device=logits.device).expand(len(logits), -1)
        scores = F.log_softmax(logits, dim=-1).gather(-1, ids.unsqueeze(-1)).sum((1, 2))
        return scores, logits[:, 0].clone()

    def continue_from(self, batch, ids, limit=128):
        inp = self.extend(self.visual(batch), [ids])
        out = self.lm(**inp, use_cache=True)
        mask = inp["attention_mask"]
        pos = inp["position_ids"][..., -1:]
        result = list(ids)
        while len(result) < limit:
            token = int(self.head(out.last_hidden_state[0, -1]).argmax())
            if token in self.eos:
                break
            result.append(token)
            pos = pos + 1
            mask = F.pad(mask, (0, 1), value=1)
            out = self.lm(
                inputs_embeds=self.lm.embed_tokens(mask.new_tensor([[token]])),
                position_ids=pos,
                attention_mask=mask,
                past_key_values=out.past_key_values,
                use_cache=True,
            )
        return self.proc.decode(result, skip_special_tokens=True)

"""Bind a frozen model and its own chat prompt for replaying complete text lines."""

from .context_paddle import ContextPaddle


class ContextOvis(ContextPaddle):
    """OvisOCR3 exposes the same decoder inputs, but uses its own text template."""

    def __init__(self, adapter):
        super().__init__(model=adapter.model, processor=adapter.processor, device=adapter.device)
        self.prompt = adapter.prompts["text"]

    def prepare(self, images, task):
        if task != "text":
            raise ValueError("OvisOCR3 span replay is only validated for text lines")
        messages = [
            [
                dict(
                    role="user",
                    content=[dict(type="image", image=im), dict(type="text", text=self.prompt)],
                )
            ]
            for im in images
        ]
        inputs = self.proc.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device)
        if not inputs["attention_mask"].all() or len(inputs["input_ids"]) != len(images):
            raise ValueError("OvisOCR3 replay expects unpadded views of equal size")
        return inputs


def line_context(spec, runtime, device, *, adapter=None):
    if spec["arch"] == "ovis":
        if adapter is None:
            from .benchmark import BenchmarkModel

            adapter = BenchmarkModel(spec, runtime, device)
        return ContextOvis(adapter)
    if spec["arch"] != "paddle":
        raise ValueError(f"Unsupported span model {spec['arch']}")
    if adapter is not None:
        return ContextPaddle(
            model=adapter.model,
            processor=adapter.processor,
            device=device,
            longest_edge=runtime["longest_edge"],
        )
    return ContextPaddle(spec["path"], device=device, longest_edge=runtime["longest_edge"])

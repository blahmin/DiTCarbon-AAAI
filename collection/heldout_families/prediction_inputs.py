"""Obtain exact call shapes from stock pipelines using zero-valued text outputs."""
from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest.mock import patch

import torch
import diffusers
import transformers
from transformers.modeling_outputs import BaseModelOutputWithPooling

from common import read_json
import adapters
from trace_prediction_graphs import instantiate


class ShapeEncoder(torch.nn.Module):
    def __init__(self, cfg, name, calls):
        super().__init__()
        self.config = SimpleNamespace(**cfg)
        self.cfg = {**cfg, **cfg.get("text_config", {})}
        self.name = name
        self.calls = calls
        self.dtype = torch.bfloat16
        self.device = torch.device("cpu")

    def forward(self, input_ids, **kwargs):
        b, length = input_ids.shape
        width = self.cfg.get("hidden_size", self.cfg.get("d_model"))
        self.calls.append(dict(component=self.name, batch=b, seq_len=length, config=self.cfg))
        hidden = torch.zeros(b, length, width, dtype=self.dtype)
        return BaseModelOutputWithPooling(
            last_hidden_state=hidden,
            pooler_output=torch.zeros(b, width, dtype=self.dtype),
            hidden_states=(hidden, hidden, hidden),
        )


class CapturedStep(Exception):
    pass


def build_shape_pipeline(model, root, revision):
    index = read_json(root / "model_index.json")
    calls = []
    components = {}
    cls = getattr(diffusers, model["pipeline"])
    for name, parameter in inspect.signature(cls.__init__).parameters.items():
        if name == "self":
            continue
        if name in ("transformer", "vae"):
            components[name] = instantiate(read_json(root / name / "config.json")).to(dtype=torch.bfloat16)
            if name == "transformer":
                keep = components[name]._keep_in_fp32_modules or []
                for path, module in components[name].named_modules():
                    if any(part in path for part in keep):
                        module.to(dtype=torch.float32)
        elif name == "scheduler":
            components[name] = getattr(diffusers, index[name][1]).from_config(
                read_json(root / name / "scheduler_config.json")
            )
        elif name.startswith("text_encoder") and name in index and index[name][1]:
            components[name] = ShapeEncoder(read_json(root / name / "config.json"), name, calls)
        elif name.startswith("tokenizer") and name in index and index[name][1]:
            tokenizer_cls = getattr(transformers, index[name][1])
            components[name] = tokenizer_cls.from_pretrained(
                model["repo"], subfolder=name, local_files_only=True,
                revision=revision,
            )
        elif name in ("pe", "pe_tokenizer", "safety_checker", "feature_extractor"):
            components[name] = None
        elif parameter.default is inspect.Parameter.empty:
            raise ValueError(f"Unaccounted required pipeline component: {name}")
    pipe = cls(**components)
    pipe.set_progress_bar_config(disable=True)
    return pipe, calls


def capture_step(pipe, model, cell, prompt, encoder_calls):
    encoder_calls.clear()
    denoiser_calls = []
    original = pipe.transformer.forward

    def capture(*args, **kwargs):
        bound = inspect.signature(original).bind(*args, **kwargs)
        values = dict(bound.arguments)
        denoiser_calls.append(values)
        if model["key"] == "zimage":
            return ([torch.zeros_like(x) for x in values["x"]],)
        x = values["hidden_states"]
        shape = list(x.shape)
        if model["key"] == "kandinsky5":
            shape[-1] = pipe.transformer.config.out_visual_dim * 4
            return SimpleNamespace(sample=torch.zeros(shape, dtype=x.dtype))
        return (torch.zeros(shape, dtype=x.dtype),)

    def stop(*args, **kwargs):
        raise CapturedStep()

    with (
        patch.object(type(pipe), "_execution_device", property(lambda _: torch.device("cpu"))),
        patch.object(pipe.transformer, "forward", capture),
        patch.object(pipe.scheduler, "step", stop),
    ):
        conditioning = adapters.encode(pipe, model, cell, prompt, device="cpu")
        kwargs = adapters.call_kwargs(pipe, model, cell, conditioning, cell["seeds"][0], device="cpu")
        kwargs["output_type"] = "latent"
        try:
            pipe(**kwargs)
        except CapturedStep:
            pass
    if not denoiser_calls:
        raise ValueError("No denoiser calls captured")
    return list(encoder_calls), denoiser_calls


def summarize(value):
    if isinstance(value, torch.Tensor):
        return dict(shape=list(value.shape), dtype=str(value.dtype))
    if isinstance(value, dict):
        return {k: summarize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [summarize(v) for v in value]
    return value

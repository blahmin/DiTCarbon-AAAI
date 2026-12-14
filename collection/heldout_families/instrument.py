"""Stage instrumentation hooks and output-shape validation."""
from __future__ import annotations


def tensor_shapes(value):
    if hasattr(value, "shape"):
        return list(value.shape)
    if isinstance(value, (list, tuple)):
        return [tensor_shapes(x) for x in value]
    return None


class StageInstrument:
    def __init__(self):
        self.originals = []
        self.window = None
        self.reset()

    def reset(self):
        self.transformer_calls = 0
        self.transformer_shapes = []
        self.decode_calls = 0
        self.latent_shape = None
        self.postprocess_calls = 0
        self.text_calls_in_generation = 0

    def wrap(self, obj, name, factory):
        old = getattr(obj, name)
        self.originals.append((obj, name, old))
        setattr(obj, name, factory(old))

    def install(self, pipe):
        def transformer(old):
            def wrapped(*args, **kw):
                self.transformer_calls += 1
                if len(self.transformer_shapes) < 3:
                    x = kw.get("hidden_states", kw.get("x", args[0] if args else None))
                    self.transformer_shapes.append(tensor_shapes(x))
                return old(*args, **kw)
            return wrapped

        def decoder(old):
            def wrapped(*args, **kw):
                self.decode_calls += 1
                if self.decode_calls == 1:
                    self.latent_shape = tensor_shapes(args[0] if args else kw.get("z"))
                    if self.window:
                        self.window.mark("denoiser_end")
                return old(*args, **kw)
            return wrapped

        def postprocess(old):
            def wrapped(*args, **kw):
                if self.postprocess_calls == 0 and self.window:
                    self.window.mark("vae_end")
                self.postprocess_calls += 1
                return old(*args, **kw)
            return wrapped

        def text_forward(old):
            def wrapped(*args, **kw):
                if self.window:
                    self.text_calls_in_generation += 1
                return old(*args, **kw)
            return wrapped

        self.wrap(pipe.transformer, "forward", transformer)
        self.wrap(pipe.vae, "decode", decoder)
        for name in ("text_encoder", "text_encoder_2"):
            module = getattr(pipe, name, None)
            if module is not None:
                self.wrap(module, "forward", text_forward)
        for attr, method in (("image_processor", "postprocess"), ("video_processor", "postprocess_video")):
            processor = getattr(pipe, attr, None)
            if processor is not None and hasattr(processor, method):
                self.wrap(processor, method, postprocess)

    def uninstall(self):
        for obj, name, old in reversed(self.originals):
            setattr(obj, name, old)
        self.originals.clear()

    def metadata(self):
        return {
            k: getattr(self, k)
            for k in (
                "transformer_calls",
                "transformer_shapes",
                "decode_calls",
                "latent_shape",
                "postprocess_calls",
                "text_calls_in_generation",
            )
        }


def partition_window(window):
    """Sum disjoint counter intervals, never subtracting overlapping intervals."""
    points = [("start", window.t0, window.e0), *window.marks, ("end", window.t1, window.e1)]
    groups = {k: [] for k in ("denoiser", "vae_decode", "post_tail")}
    stage = "denoiser"
    for left, right in zip(points, points[1:]):
        label = left[0]
        if label == "denoiser_end":
            stage = "vae_decode"
        elif label == "vae_end":
            stage = "post_tail"
        groups[stage].append(window._segment(left[1], right[1], left[2], right[2]))
    result = {}
    for key, segments in groups.items():
        if not segments:
            result[key] = None
            continue
        sec = sum(s["window_s"] for s in segments)
        def total(field):
            vals = [s.get(field) for s in segments]
            return sum(vals) if all(v is not None for v in vals) else None
        energy = total("energy_counter_J")
        result[key] = dict(
            window_s=sec,
            energy_counter_J=energy,
            energy_trapezoid_J=total("energy_trapezoid_J"),
            mean_power_w=energy / sec if energy is not None and sec else None,
            intervals=segments,
        )
    return result


def validate_output(output, cell):
    import torch

    tensor = getattr(output, "frames", None)
    if tensor is None:
        tensor = getattr(output, "images", None)
    if not isinstance(tensor, torch.Tensor):
        raise RuntimeError(f"Expected pt output, got {type(tensor).__name__}")
    expected = (
        (1, 3, cell["height"], cell["width"])
        if cell["media"] == "image"
        else (1, cell["frames"], 3, cell["height"], cell["width"])
    )
    alternatives = [expected]
    if cell["media"] == "video":
        alternatives.append((1, 3, cell["frames"], cell["height"], cell["width"]))
    if tuple(tensor.shape) not in alternatives:
        raise RuntimeError(f"Output geometry mismatch: {list(tensor.shape)} expected {alternatives}")
    flat = tensor.reshape(-1)
    for chunk in flat.split(1 << 20):
        if not bool(torch.isfinite(chunk).all()):
            raise RuntimeError("Non-finite generated output")
    return list(tensor.shape)

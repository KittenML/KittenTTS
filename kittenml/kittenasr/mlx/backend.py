"""Kitten-ASR on MLX: the whole model on an Apple-silicon GPU, without torch.

The PyTorch backend runs on the CPU on a Mac. This one runs the audio encoder
and the decoder on the GPU through MLX, reading the checkpoint directly, and
keeps the int8/int4 builds packed in memory rather than expanding them to bf16
(see `loader.py`). Feature extraction, prompting, chunking and the enriched
markup parsing are the same code the other backends use.
"""

import importlib.util

from ..processing import KittenASRProcessor

DTYPES = ("bfloat16", "float16", "float32")
EOS_TOKEN_IDS = (151645, 151643)


def validate_environment():
    if importlib.util.find_spec("mlx") is None:
        raise ImportError('Install the optional backend with pip install "kittenml[mlx]"')


def _resolve_dtype(mx, dtype):
    if dtype is None:
        return mx.bfloat16
    name = str(dtype).removeprefix("torch.").removeprefix("mlx.core.")
    if name not in DTYPES:
        raise ValueError(f"dtype must be one of {DTYPES}, not {dtype!r}")
    return getattr(mx, name)


class MLXBackend:
    def __init__(self, model_path, cache_dir=None, device=None, dtype=None, quantization=None):
        validate_environment()
        import mlx.core as mx

        from .loader import load_config, load_weights
        from .model import KittenASRModel

        if device is not None:
            if str(device) not in ("gpu", "cpu"):
                raise ValueError(f"the MLX backend takes device='gpu' or 'cpu', not {device!r}")
            mx.set_default_device(getattr(mx, str(device)))
        self.mx = mx
        self.device = mx.default_device()
        self.dtype = _resolve_dtype(mx, dtype)

        config = load_config(model_path, cache_dir)
        if config.get("model_type") != "kitten_asr":
            raise ValueError(f"not a Kitten-ASR checkpoint: model_type={config.get('model_type')!r}")
        weights, self.quantized = load_weights(model_path, cache_dir, quantization, self.dtype)
        self.model = KittenASRModel(config, weights)
        mx.eval(self.model.parameters())
        eos = config.get("eos_token_id")
        self.eos_token_ids = set(EOS_TOKEN_IDS) | (set(eos) if isinstance(eos, list)
                                                   else {eos} if eos is not None else set())
        self.processor = KittenASRProcessor.from_pretrained(
            model_path, cache_dir=cache_dir, fix_mistral_regex=True)

    def generate(self, prompts, wavs, max_new_tokens, batch_size):
        outputs = []
        for start in range(0, len(prompts), batch_size):
            inputs = self.processor(
                text=prompts[start:start + batch_size],
                audio=wavs[start:start + batch_size],
                return_tensors="np",
                padding=True,
            )
            tokens = self.model.generate(
                inputs["input_ids"], inputs["attention_mask"], inputs["input_features"],
                inputs["feature_attention_mask"].sum(-1), max_new_tokens, self.eos_token_ids)
            outputs.extend(self.processor.batch_decode(
                tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False))
        return outputs

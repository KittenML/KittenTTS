"""Kitten-ASR checkpoints read straight into MLX arrays.

Full-precision checkpoints are loaded as they are. Packed int8/int4 builds
(see `quantization.py`) stay packed: their weights are affine-quantized in
groups, `w = (q - zero) * scale`, which is MLX's own quantized format,
`w = scale * q + bias`, with `bias = -zero * scale`. So the codes on disk are
repacked into MLX's nibble/byte order and multiplied in place by
`mx.quantized_matmul`, and the model occupies about as much memory as its
download instead of being expanded to bf16 first. A tensor MLX's kernels cannot
take (the conv kernels, whose rows are not a whole number of groups) is
dequantized instead.
"""

import json
import os

import numpy as np

import mlx.core as mx

from ..quantization import find_quantized_files

# The group widths MLX's quantized kernels exist for, widest first.
MLX_GROUP_SIZES = (128, 64, 32)
MLX_BITS = (2, 3, 4, 5, 6, 8)


class Quantized:
    """One weight in MLX's packed form: the arguments `mx.quantized_matmul` takes."""

    def __init__(self, codes, scales, biases, group_size, bits):
        self.codes, self.scales, self.biases = codes, scales, biases
        self.group_size, self.bits = group_size, bits

    @property
    def shape(self):
        return (self.codes.shape[0], self.codes.shape[1] * 32 // self.bits)


def _model_file(model_path, name, cache_dir):
    """A file from the checkpoint root, downloading it when the model is on the Hub."""
    if os.path.isdir(model_path):
        path = os.path.join(model_path, name)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        return path
    from huggingface_hub import hf_hub_download

    return hf_hub_download(model_path, name, cache_dir=cache_dir)


def load_config(model_path, cache_dir=None):
    with open(_model_file(model_path, "config.json", cache_dir)) as handle:
        return json.load(handle)


def _full_precision_files(model_path, cache_dir):
    try:
        return [_model_file(model_path, "model.safetensors", cache_dir)]
    except Exception as single_error:
        try:
            index = _model_file(model_path, "model.safetensors.index.json", cache_dir)
        except Exception:
            raise single_error from None
    with open(index) as handle:
        shards = sorted(set(json.load(handle)["weight_map"].values()))
    return [_model_file(model_path, shard, cache_dir) for shard in shards]


def load_weights(model_path, cache_dir=None, quantization=None, dtype=mx.bfloat16):
    """Read a checkpoint as `{name: mx.array | Quantized}` and whether it was packed.

    Names are the checkpoint's own, `thinker.` prefix included.
    """
    quantized_files = find_quantized_files(model_path, cache_dir=cache_dir,
                                           quantization=quantization)
    if quantized_files is not None:
        return _load_packed(*quantized_files, dtype=dtype), True

    weights = {}
    for path in _full_precision_files(model_path, cache_dir):
        for name, tensor in mx.load(path).items():
            weights[name] = _cast(tensor, dtype)
    return weights, False


def _cast(tensor, dtype):
    return tensor.astype(dtype) if mx.issubdtype(tensor.dtype, mx.floating) else tensor


def _load_packed(meta_path, weights_path, dtype):
    with open(meta_path) as handle:
        meta = json.load(handle)["tensors"]
    tensors = mx.load(weights_path)
    weights = {}
    for name, entry in meta.items():
        values = unpack_bits(np.array(tensors.pop(name + ".q")), entry["bits"], entry["cols"])
        scale = np.array(tensors.pop(name + ".scale").astype(mx.float32))
        zero = np.array(tensors.pop(name + ".zero").astype(mx.float32))
        weights[name] = _to_mlx(values, scale, zero, entry, dtype)
        # One tensor at a time, so the unpacked codes of every layer are never
        # held at once.
        mx.eval(weights[name].codes if isinstance(weights[name], Quantized) else weights[name])
    for name, tensor in tensors.items():
        if name.endswith((".q", ".scale", ".zero")):
            raise ValueError(f"packed tensor {name!r} has no entry in quant_meta.json")
        weights[name] = _cast(tensor, dtype)
    return weights


def unpack_bits(packed, bits, n_values):
    """The exporter's MSB-first bit stream -> one uint8 per value (numpy)."""
    packed = np.ascontiguousarray(packed, dtype=np.uint8)
    rows = packed.shape[0]
    if 8 % bits == 0:
        per_byte = 8 // bits
        shifts = np.array([8 - bits * (i + 1) for i in range(per_byte)], np.uint8)
        values = (packed[..., None] >> shifts) & ((1 << bits) - 1)
        return values.reshape(rows, -1)[:, :n_values]
    stream = np.unpackbits(packed, axis=1)[:, : n_values * bits].reshape(rows * n_values, bits)
    pad = np.zeros((rows * n_values, 8 - bits), np.uint8)
    return np.packbits(np.concatenate([pad, stream], axis=1), axis=1).reshape(rows, n_values)


def _mlx_group(group, cols):
    """The widest MLX group size that tiles one of the checkpoint's groups exactly."""
    for size in MLX_GROUP_SIZES:
        if group % size == 0 and cols % size == 0:
            return size
    return None


def _to_mlx(values, scale, zero, entry, dtype):
    bits, group, cols, shape = entry["bits"], entry["group"], entry["cols"], entry["shape"]
    mlx_group = _mlx_group(group, cols) if len(shape) == 2 and bits in MLX_BITS else None
    if mlx_group is None:
        grouped = values.astype(np.float32).reshape(values.shape[0], -1, group)
        dense = (grouped - zero[..., None]) * scale[..., None]
        return mx.array(dense.reshape(shape)).astype(dtype)

    # A checkpoint group wider than MLX allows (int8 keeps one scale per row)
    # is the same affine map repeated over each of the narrower MLX groups.
    repeat = group // mlx_group
    scales = np.repeat(scale, repeat, axis=1)
    biases = np.repeat(-zero * scale, repeat, axis=1)
    return Quantized(_pack_codes(values, bits), mx.array(scales).astype(dtype),
                     mx.array(biases).astype(dtype), mlx_group, bits)


def _pack_codes(values, bits):
    """uint8 codes -> the little-endian bit stream of uint32 words MLX reads."""
    rows, cols = values.shape
    if 32 % bits == 0:
        per_word = 32 // bits
        shifts = np.arange(0, 32, bits, dtype=np.uint32)
        words = values.reshape(rows, cols // per_word, per_word).astype(np.uint32) << shifts
        return mx.array(np.bitwise_or.reduce(words, axis=-1))
    # Widths that straddle words (3, 5, 6 bits): lay the codes end to end,
    # least significant bit first.
    stream = np.unpackbits(values[..., None], axis=-1, bitorder="little")[..., :bits]
    packed = np.packbits(stream.reshape(rows, -1), axis=-1, bitorder="little")
    return mx.array(packed.view(np.uint32))

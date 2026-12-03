"""The Kitten-ASR architecture (Qwen3-ASR) as MLX modules.

A Whisper-style audio encoder -- three strided convolutions over windows of
mel frames, then a transformer that attends within fixed blocks -- feeding a
Qwen3 decoder whose audio placeholder tokens are replaced by the encoder's
output. A port of `modeling.py` for inference only.

Modules are built from the loaded weights rather than initialised and then
overwritten, so a 2B checkpoint never allocates a random copy of itself, and
any weight the checkpoint lacks or carries in excess is an error at load time.

One simplification is exact rather than approximate: the decoder's MRoPE gives
the temporal, height and width sections the same position ids for audio and
text alike, so the interleaving changes nothing and it is ordinary RoPE.
"""

import math

import numpy as np

import mlx.core as mx
import mlx.nn as nn

from .loader import Quantized

PREFIX = "thinker."


def _aftercnn_lengths(lengths):
    """Encoder output length for `lengths` mel frames (`modeling._get_feat_extract_output_lengths`)."""
    lengths = np.asarray(lengths)
    leave = lengths % 100
    feat = (leave - 1) // 2 + 1
    return ((feat - 1) // 2 + 1 - 1) // 2 + 1 + (lengths // 100) * 13


class Weights:
    """The checkpoint's tensors, handed out once each so leftovers can be reported."""

    def __init__(self, tensors):
        self.tensors = dict(tensors)

    def take(self, name, optional=False):
        key = PREFIX + name
        if key not in self.tensors:
            if optional:
                return None
            raise ValueError(f"the checkpoint has no {key!r}")
        return self.tensors.pop(key)

    def dense(self, name, optional=False):
        tensor = self.take(name, optional)
        if isinstance(tensor, Quantized):
            tensor = mx.dequantize(tensor.codes, tensor.scales, tensor.biases,
                                   group_size=tensor.group_size, bits=tensor.bits)
        return tensor

    def linear(self, name, bias=True):
        weight = self.take(f"{name}.weight")
        bias = self.dense(f"{name}.bias") if bias else None
        if isinstance(weight, Quantized):
            return QuantizedLinear(weight, bias)
        return Linear(weight, bias)

    def check_used(self):
        if self.tensors:
            raise ValueError(f"the checkpoint holds {len(self.tensors)} weights this "
                             f"architecture has no place for: {sorted(self.tensors)[:5]}")


class Linear(nn.Module):
    def __init__(self, weight, bias=None):
        super().__init__()
        self.weight = weight
        if bias is not None:
            self.bias = bias

    def __call__(self, x):
        if "bias" in self:
            return mx.addmm(self.bias, x, self.weight.T)
        return x @ self.weight.T


class QuantizedLinear(nn.Module):
    def __init__(self, q, bias=None):
        super().__init__()
        self.weight, self.scales, self.biases = q.codes, q.scales, q.biases
        self.group_size, self.bits = q.group_size, q.bits
        if bias is not None:
            self.bias = bias

    def __call__(self, x):
        y = mx.quantized_matmul(x, self.weight, self.scales, self.biases, transpose=True,
                                group_size=self.group_size, bits=self.bits)
        return y + self.bias if "bias" in self else y


class Embedding(nn.Module):
    """Token embedding, also used as the tied output projection."""

    def __init__(self, weight):
        super().__init__()
        if isinstance(weight, Quantized):
            self.weight, self.scales, self.biases = weight.codes, weight.scales, weight.biases
            self.group_size, self.bits = weight.group_size, weight.bits
        else:
            self.weight = weight
            self.bits = None

    def __call__(self, ids):
        if self.bits is None:
            return self.weight[ids]
        flat = ids.reshape(-1)
        rows = mx.dequantize(self.weight[flat], self.scales[flat], self.biases[flat],
                             group_size=self.group_size, bits=self.bits)
        return rows.reshape(*ids.shape, -1)

    def as_linear(self, x):
        if self.bits is None:
            return x @ self.weight.T
        return mx.quantized_matmul(x, self.weight, self.scales, self.biases, transpose=True,
                                   group_size=self.group_size, bits=self.bits)


class LayerNorm(nn.Module):
    def __init__(self, weights, name, eps=1e-5):
        super().__init__()
        self.weight = weights.dense(f"{name}.weight")
        self.bias = weights.dense(f"{name}.bias")
        self.eps = eps

    def __call__(self, x):
        return mx.fast.layer_norm(x, self.weight, self.bias, self.eps)


class RMSNorm(nn.Module):
    def __init__(self, weights, name, eps):
        super().__init__()
        self.weight = weights.dense(f"{name}.weight")
        self.eps = eps

    def __call__(self, x):
        return mx.fast.rms_norm(x, self.weight, self.eps)


class Conv2d(nn.Module):
    """A stride-2, padding-1 convolution with the checkpoint's OIHW kernel."""

    def __init__(self, weights, name):
        super().__init__()
        self.weight = weights.dense(f"{name}.weight").transpose(0, 2, 3, 1)  # -> OHWI
        self.bias = weights.dense(f"{name}.bias")

    def __call__(self, x):
        return mx.conv2d(x, self.weight, stride=2, padding=1) + self.bias


# --------------------------------------------------------------------------- audio


class AudioEncoderLayer(nn.Module):
    def __init__(self, weights, name, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.self_attn_layer_norm = LayerNorm(weights, f"{name}.self_attn_layer_norm")
        self.q_proj = weights.linear(f"{name}.self_attn.q_proj")
        self.k_proj = weights.linear(f"{name}.self_attn.k_proj")
        self.v_proj = weights.linear(f"{name}.self_attn.v_proj")
        self.out_proj = weights.linear(f"{name}.self_attn.out_proj")
        self.final_layer_norm = LayerNorm(weights, f"{name}.final_layer_norm")
        self.fc1 = weights.linear(f"{name}.fc1")
        self.fc2 = weights.linear(f"{name}.fc2")

    def __call__(self, x, mask):
        """`x` is (blocks, block_len, dim); attention never crosses a block."""
        blocks, length, dim = x.shape
        h = self.self_attn_layer_norm(x)
        q, k, v = (proj(h).reshape(blocks, length, self.n_heads, -1).transpose(0, 2, 1, 3)
                   for proj in (self.q_proj, self.k_proj, self.v_proj))
        scale = q.shape[-1] ** -0.5
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
        x = x + self.out_proj(out.transpose(0, 2, 1, 3).reshape(blocks, length, dim))
        return x + self.fc2(nn.gelu(self.fc1(self.final_layer_norm(x))))


def _sinusoids(length, channels, max_timescale=10000):
    increment = np.log(max_timescale) / (channels // 2 - 1)
    inv = np.exp(-increment * np.arange(channels // 2, dtype=np.float32))
    scaled = np.arange(length, dtype=np.float32)[:, None] * inv[None, :]
    return np.concatenate([np.sin(scaled), np.cos(scaled)], axis=1).astype(np.float32)


class AudioEncoder(nn.Module):
    def __init__(self, config, weights):
        super().__init__()
        p = "audio_tower"
        self.n_window = config["n_window"]
        self.n_window_infer = config["n_window_infer"]
        self.conv2d1 = Conv2d(weights, f"{p}.conv2d1")
        self.conv2d2 = Conv2d(weights, f"{p}.conv2d2")
        self.conv2d3 = Conv2d(weights, f"{p}.conv2d3")
        self.conv_out = weights.linear(f"{p}.conv_out", bias=False)
        self.layers = [AudioEncoderLayer(weights, f"{p}.layers.{i}",
                                         config["encoder_attention_heads"])
                       for i in range(config["encoder_layers"])]
        self.ln_post = LayerNorm(weights, f"{p}.ln_post")
        self.proj1 = weights.linear(f"{p}.proj1")
        self.proj2 = weights.linear(f"{p}.proj2")
        self._positions = mx.array(_sinusoids(config["max_source_positions"], config["d_model"]))

    def __call__(self, features):
        """Mel features `(num_mel_bins, frames)` of one audio -> `(tokens, output_dim)`.

        Mirrors `KittenASRAudioEncoder.forward` step for step, including padding
        only up to the longest window, which changes the conv outputs next to the
        padding and so is part of what the checkpoint was trained on.
        """
        frames = features.shape[1]
        window = self.n_window * 2
        n_chunks = -(-frames // window)
        lengths = [window] * n_chunks
        if frames % window:
            lengths[-1] = frames % window
        padded_len = max(lengths)

        x = mx.pad(features, [(0, 0), (0, n_chunks * padded_len - frames)]) \
            if n_chunks > 1 else features
        # (mel, chunks*len) -> (chunks, mel, len, 1): height is mel, width is time.
        x = x.reshape(features.shape[0], n_chunks, padded_len).transpose(1, 0, 2)[..., None]
        x = nn.gelu(self.conv2d1(x.astype(self._dtype)))
        x = nn.gelu(self.conv2d2(x))
        x = nn.gelu(self.conv2d3(x))
        chunks, freq, time, channels = x.shape
        x = self.conv_out(x.transpose(0, 2, 3, 1).reshape(chunks, time, channels * freq))
        x = x + self._positions[:time].astype(x.dtype)

        valid = [int(n) for n in _aftercnn_lengths(lengths)]
        hidden = mx.concatenate([x[i, :n] for i, n in enumerate(valid)], axis=0)

        # Attention runs within blocks of `block` tokens, the last one shorter.
        total = hidden.shape[0]
        block = max(valid) * (self.n_window_infer // window)
        n_blocks = -(-total // block)
        hidden = mx.pad(hidden, [(0, n_blocks * block - total), (0, 0)])
        hidden = hidden.reshape(n_blocks, block, -1)
        mask = None
        if total % block:
            key_valid = mx.arange(n_blocks * block).reshape(n_blocks, block) < total
            mask = key_valid[:, None, None, :]
        for layer in self.layers:
            hidden = layer(hidden, mask)
        hidden = hidden.reshape(n_blocks * block, -1)[:total]
        return self.proj2(nn.gelu(self.proj1(self.ln_post(hidden))))

    @property
    def _dtype(self):
        return self.conv2d1.weight.dtype


# --------------------------------------------------------------------------- text


def _rotate_half(x):
    half = x.shape[-1] // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


class TextAttention(nn.Module):
    def __init__(self, config, weights, name):
        super().__init__()
        self.n_heads = config["num_attention_heads"]
        self.n_kv_heads = config["num_key_value_heads"]
        self.head_dim = config.get("head_dim") or config["hidden_size"] // self.n_heads
        bias = config.get("attention_bias", False)
        self.q_proj = weights.linear(f"{name}.q_proj", bias)
        self.k_proj = weights.linear(f"{name}.k_proj", bias)
        self.v_proj = weights.linear(f"{name}.v_proj", bias)
        self.o_proj = weights.linear(f"{name}.o_proj", bias)
        self.q_norm = RMSNorm(weights, f"{name}.q_norm", config["rms_norm_eps"])
        self.k_norm = RMSNorm(weights, f"{name}.k_norm", config["rms_norm_eps"])

    def __call__(self, x, rope, mask, cache):
        batch, length, _ = x.shape
        q = self.q_norm(self.q_proj(x).reshape(batch, length, self.n_heads, -1))
        k = self.k_norm(self.k_proj(x).reshape(batch, length, self.n_kv_heads, -1))
        v = self.v_proj(x).reshape(batch, length, self.n_kv_heads, -1)
        q, k, v = (t.transpose(0, 2, 1, 3) for t in (q, k, v))
        cos, sin = rope
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        k, v = cache.update_and_fetch(k, v)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim ** -0.5,
                                                   mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(batch, length, -1))


class TextLayer(nn.Module):
    def __init__(self, config, weights, name):
        super().__init__()
        eps = config["rms_norm_eps"]
        self.input_layernorm = RMSNorm(weights, f"{name}.input_layernorm", eps)
        self.self_attn = TextAttention(config, weights, f"{name}.self_attn")
        self.post_attention_layernorm = RMSNorm(weights, f"{name}.post_attention_layernorm", eps)
        self.gate_proj = weights.linear(f"{name}.mlp.gate_proj", bias=False)
        self.up_proj = weights.linear(f"{name}.mlp.up_proj", bias=False)
        self.down_proj = weights.linear(f"{name}.mlp.down_proj", bias=False)

    def __call__(self, x, rope, mask, cache):
        x = x + self.self_attn(self.input_layernorm(x), rope, mask, cache)
        h = self.post_attention_layernorm(x)
        return x + self.down_proj(nn.silu(self.gate_proj(h)) * self.up_proj(h))


class KVCache:
    """One layer's keys and values, grown in blocks rather than per token."""

    step = 256

    def __init__(self):
        self.keys = self.values = None
        self.offset = 0

    def update_and_fetch(self, keys, values):
        length = keys.shape[2]
        if self.keys is None or self.offset + length > self.keys.shape[2]:
            capacity = -(-(self.offset + length) // self.step) * self.step
            grown_k = mx.zeros((*keys.shape[:2], capacity, keys.shape[3]), keys.dtype)
            grown_v = mx.zeros((*values.shape[:2], capacity, values.shape[3]), values.dtype)
            if self.keys is not None:
                grown_k[..., :self.offset, :] = self.keys[..., :self.offset, :]
                grown_v[..., :self.offset, :] = self.values[..., :self.offset, :]
            self.keys, self.values = grown_k, grown_v
        self.keys[..., self.offset:self.offset + length, :] = keys
        self.values[..., self.offset:self.offset + length, :] = values
        self.offset += length
        return self.keys[..., :self.offset, :], self.values[..., :self.offset, :]


class TextModel(nn.Module):
    def __init__(self, config, weights):
        super().__init__()
        scaling = config.get("rope_scaling") or {}
        rope_type = scaling.get("rope_type", scaling.get("type", "default"))
        if rope_type != "default":
            raise ValueError(f"the MLX backend implements default RoPE, not {rope_type!r}")
        self.embed_tokens = Embedding(weights.take("model.embed_tokens.weight"))
        self.layers = [TextLayer(config, weights, f"model.layers.{i}")
                       for i in range(config["num_hidden_layers"])]
        self.norm = RMSNorm(weights, "model.norm", config["rms_norm_eps"])
        lm_head = weights.take("lm_head.weight", optional=True)
        self.lm_head = None if lm_head is None else Embedding(lm_head)
        head_dim = config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]
        self._inv_freq = mx.array(
            1.0 / (config["rope_theta"] ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim)))

    def rope(self, positions, dtype):
        """cos/sin for `(batch, length)` positions, shaped to broadcast over heads."""
        freqs = positions.astype(mx.float32)[..., None] * self._inv_freq
        emb = mx.concatenate([freqs, freqs], axis=-1)[:, None]
        return mx.cos(emb).astype(dtype), mx.sin(emb).astype(dtype)

    def __call__(self, embeddings, positions, mask, cache):
        """Logits at the last position, in float32."""
        rope = self.rope(positions, embeddings.dtype)
        hidden = embeddings
        for layer, layer_cache in zip(self.layers, cache):
            hidden = layer(hidden, rope, mask, layer_cache)
        hidden = self.norm(hidden[:, -1, :])
        head = self.lm_head or self.embed_tokens
        return head.as_linear(hidden).astype(mx.float32)

    def new_cache(self):
        return [KVCache() for _ in self.layers]


class KittenASRModel(nn.Module):
    """Audio encoder plus decoder, with greedy decoding over a padded batch."""

    def __init__(self, config, tensors):
        super().__init__()
        thinker = config["thinker_config"]
        weights = Weights(tensors)
        self.audio_tower = AudioEncoder(thinker["audio_config"], weights)
        self.model = TextModel(thinker["text_config"], weights)
        weights.check_used()
        self.audio_token_id = thinker["audio_token_id"]

    def encode_audio(self, features, lengths):
        """Padded `(batch, mel, frames)` features -> one `(tokens, dim)` array per audio."""
        return [self.audio_tower(mx.array(f[:, :int(n)])) for f, n in zip(features, lengths)]

    def generate(self, input_ids, attention_mask, features, feature_lengths,
                 max_new_tokens, eos_token_ids):
        """Greedy decoding of a left-padded batch. Returns token ids per row, eos excluded."""
        input_ids = np.asarray(input_ids)
        attention_mask = np.asarray(attention_mask).astype(bool)
        batch, length = input_ids.shape
        eos = np.array(sorted(eos_token_ids))

        embeddings = self.model.embed_tokens(mx.array(input_ids))
        audio = self.encode_audio(features, feature_lengths)
        slots = np.flatnonzero(input_ids.reshape(-1) == self.audio_token_id)
        audio = mx.concatenate(audio, axis=0) if audio else None
        if audio is None or audio.shape[0] != slots.size:
            raise ValueError(f"the prompts hold {slots.size} audio tokens but the encoder "
                             f"produced {0 if audio is None else audio.shape[0]}")
        flat = embeddings.reshape(batch * length, -1)
        flat[mx.array(slots)] = audio.astype(flat.dtype)
        embeddings = flat.reshape(batch, length, -1)

        # Left padding: each row counts positions from its first real token, and a
        # pad position may attend to itself only, which keeps it finite.
        positions = np.maximum(np.cumsum(attention_mask, axis=1) - 1, 0)
        causal = np.tril(np.ones((length, length), bool))
        mask = causal[None] & (attention_mask[:, None, :] | np.eye(length, dtype=bool)[None])
        key_valid = attention_mask

        cache = self.model.new_cache()
        logits = self.model(embeddings, mx.array(positions), mx.array(mask[:, None]), cache)
        next_position = positions[:, -1] + 1

        generated = [[] for _ in range(batch)]
        done = np.zeros(batch, bool)
        key_valid = np.concatenate([key_valid, np.ones((batch, max_new_tokens), bool)], axis=1)
        for step in range(max_new_tokens):
            token = mx.argmax(logits, axis=-1)
            values = np.array(token)
            for row in np.flatnonzero(~done):
                if values[row] in eos:
                    done[row] = True
                else:
                    generated[row].append(int(values[row]))
            if done.all() or step == max_new_tokens - 1:
                break
            # Finished rows keep stepping with an eos token; their output is ignored.
            values = np.where(done, eos[0], values)
            mask = key_valid[:, None, None, :length + step + 1]
            logits = self.model(self.model.embed_tokens(mx.array(values)[:, None]),
                                mx.array(next_position + step)[:, None],
                                mx.array(mask), cache)
        return generated

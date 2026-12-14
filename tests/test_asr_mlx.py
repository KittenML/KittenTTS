"""Kitten-ASR's MLX backend against the PyTorch model, on a tiny random checkpoint."""

import json
from unittest import mock

import numpy as np
import pytest

torch = pytest.importorskip("torch")
mx = pytest.importorskip("mlx.core", reason="the MLX backend is an optional extra")

from kittenml.kittenasr.mlx import loader  # noqa: E402
from kittenml.kittenasr.mlx.model import KittenASRModel  # noqa: E402
from kittenml.kittenasr.quantization import dequantize_tensor  # noqa: E402

AUDIO_TOKEN = 250
EOS = (151645, 151643)   # what the torch model stops on; outside this vocabulary


def _pack_bits(values, bits):
    """The exporter's MSB-first packing (as in test_asr_quantization.py)."""
    array = values.astype(np.uint8)
    rows, cols = array.shape
    stream = np.unpackbits(array.reshape(-1, 1), axis=1)[:, 8 - bits:]
    return np.packbits(stream.reshape(rows, cols * bits), axis=1)


@pytest.mark.parametrize("bits, group, cols", [(4, 128, 256), (8, 512, 512), (4, 64, 192),
                                               (3, 128, 128), (4, 9, 36)])
def test_packed_weights_match_the_torch_dequantization(bits, group, cols):
    """MLX's affine form `scale*q + bias` reproduces `(q - zero) * scale`."""
    rng = np.random.default_rng(bits * 1000 + cols)
    rows = 6
    values = rng.integers(0, 2 ** bits, (rows, cols)).astype(np.uint8)
    scale = rng.uniform(0.01, 0.1, (rows, cols // group)).astype(np.float16)
    zero = rng.uniform(0, 2 ** bits - 1, (rows, cols // group)).astype(np.float16)
    packed = _pack_bits(values, bits)
    entry = {"bits": bits, "group": group, "cols": cols, "shape": [rows, cols]}
    reference = dequantize_tensor(entry, {"w.q": torch.from_numpy(packed),
                                          "w.scale": torch.from_numpy(scale),
                                          "w.zero": torch.from_numpy(zero)}, "w").numpy()

    unpacked = loader.unpack_bits(packed, bits, cols)
    assert np.array_equal(unpacked, values)
    got = loader._to_mlx(unpacked, scale.astype(np.float32), zero.astype(np.float32),
                         entry, mx.float32)
    if isinstance(got, loader.Quantized):
        assert got.shape == (rows, cols)
        got = mx.dequantize(got.codes, got.scales, got.biases,
                            group_size=got.group_size, bits=got.bits)
    else:
        assert group % 32, "a group MLX can tile should have stayed packed"
    np.testing.assert_allclose(np.array(got), reference, rtol=1e-5, atol=1e-6)


def _tiny_torch_model():
    from transformers import AutoModel

    from kittenml.kittenasr.auto import register_auto_classes
    from kittenml.kittenasr.configuration import KittenASRConfig

    register_auto_classes()
    config = KittenASRConfig(thinker_config={
        "audio_config": {"num_mel_bins": 32, "encoder_layers": 2, "encoder_attention_heads": 2,
                         "encoder_ffn_dim": 64, "d_model": 32, "output_dim": 48,
                         "n_window": 50, "n_window_infer": 200, "downsample_hidden_size": 8,
                         "max_source_positions": 1500},
        "text_config": {"vocab_size": 300, "hidden_size": 48, "intermediate_size": 96,
                        "num_hidden_layers": 2, "num_attention_heads": 4,
                        "num_key_value_heads": 2, "head_dim": 16, "rope_theta": 10000.0,
                        "rope_scaling": {"rope_type": "default", "mrope_section": [4, 2, 2],
                                         "interleaved": True},
                        "tie_word_embeddings": True},
        "audio_token_id": AUDIO_TOKEN,
    })
    torch.manual_seed(0)
    model = AutoModel.from_config(config, attn_implementation="eager").float().eval()
    # Untrained norms are all ones and biases all zeros; perturb them so a
    # misplaced norm or bias cannot go unnoticed.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.ndim == 1:
                param.add_(torch.randn_like(param) * 0.1)
    return model


def _mlx_twin(model):
    state = model.state_dict()
    if state["thinker.lm_head.weight"].data_ptr() == state["thinker.model.embed_tokens.weight"].data_ptr():
        del state["thinker.lm_head.weight"]   # tied, and stored once on disk
    weights = {name: mx.array(t.numpy()) for name, t in state.items()}
    return KittenASRModel(model.config.to_dict(), weights)


def _windowed_audio_attention(audio_tower):
    """Make the torch encoder attend within its `cu_seqlens` windows.

    Its sdpa/eager path builds the windows and then ignores them; flash
    attention, vLLM and the upstream implementation honour them, and so does
    the MLX backend. `_prepare_attention_mask` is the torch model's own
    rendering of those windows as a mask.
    """
    from kittenml.kittenasr.modeling import KittenASRAudioAttention

    forward = KittenASRAudioAttention.forward

    def windowed(self, hidden_states, cu_seqlens=None, attention_mask=None, **kwargs):
        mask = audio_tower._prepare_attention_mask(hidden_states, cu_seqlens)
        return forward(self, hidden_states, cu_seqlens=cu_seqlens, attention_mask=mask, **kwargs)

    return mock.patch.object(KittenASRAudioAttention, "forward", windowed)


@pytest.mark.parametrize("frames", [37, 100, 700, 1234])
def test_audio_encoder_matches_torch(frames):
    """Partial and whole conv windows, one attention block and several."""
    model = _tiny_torch_model()
    twin = _mlx_twin(model)
    features = torch.randn(1, 32, frames)
    with torch.no_grad(), _windowed_audio_attention(model.thinker.audio_tower):
        reference = model.thinker.get_audio_features(
            features, feature_attention_mask=torch.ones(1, frames, dtype=torch.long)).numpy()
    got = np.array(twin.encode_audio(features.numpy(), [frames])[0])
    assert got.shape == reference.shape
    np.testing.assert_allclose(got, reference, rtol=1e-4, atol=1e-5)


def test_greedy_decoding_matches_torch_on_a_left_padded_batch():
    from kittenml.kittenasr.mlx.model import _aftercnn_lengths

    model = _tiny_torch_model()
    twin = _mlx_twin(model)
    frames = [180, 420]
    features = torch.zeros(2, 32, max(frames))
    feature_mask = torch.zeros(2, max(frames), dtype=torch.long)
    for row, n in enumerate(frames):
        features[row, :, :n] = torch.randn(32, n)
        feature_mask[row, :n] = 1
    prompts = [[5, 6] + [AUDIO_TOKEN] * int(_aftercnn_lengths(n)) + [7, 8, 9, 10][:row + 2]
               for row, n in enumerate(frames)]
    width = max(map(len, prompts))
    input_ids = torch.tensor([[0] * (width - len(p)) + p for p in prompts])
    attention_mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts])

    with torch.no_grad():
        generated = model.generate(input_ids=input_ids, attention_mask=attention_mask,
                                   input_features=features,
                                   feature_attention_mask=feature_mask,
                                   max_new_tokens=12, eos_token_id=list(EOS))
    reference = generated.sequences[:, width:].tolist()
    got = twin.generate(input_ids.numpy(), attention_mask.numpy(), features.numpy(),
                        feature_mask.sum(-1).numpy(), 12, set(EOS))
    assert got == reference


def test_leftover_and_missing_weights_are_refused():
    model = _tiny_torch_model()
    config = model.config.to_dict()
    weights = {name: mx.array(t.numpy()) for name, t in model.state_dict().items()}
    weights.pop("thinker.lm_head.weight")
    with pytest.raises(ValueError, match="no place for"):
        KittenASRModel(config, {**weights, "thinker.extra.weight": mx.zeros(1)})
    weights.pop("thinker.model.norm.weight")
    with pytest.raises(ValueError, match="model.norm.weight"):
        KittenASRModel(config, weights)


def test_backend_validation():
    from kittenml.kittenasr.get_model import KittenASR, _resolve_backend

    assert _resolve_backend(None) == "torch"
    assert _resolve_backend("mlx") == "mlx"
    with pytest.raises(ValueError, match="backend must"):
        _resolve_backend("tpu")
    with pytest.raises(ValueError, match="device='gpu' or 'cpu'"):
        KittenASR(backend="mlx", device="cuda")
    with pytest.raises(ValueError, match="dtype must"):
        from kittenml.kittenasr.mlx.backend import _resolve_dtype
        _resolve_dtype(mx, "int8")


def test_cq_build_loads_as_dense_weights(tmp_path):
    folder = tmp_path / "int2"
    folder.mkdir()
    entry = {"bits": 2, "group": 4, "cols": 4, "shape": [1, 4],
             "codebook": [-3., -1., 1., 3.]}
    (folder / "quant_meta.json").write_text(json.dumps({"tensors": {"w": entry}}))
    mx.save_safetensors(str(folder / "quantized.safetensors"), {
        "w.q": mx.array([[0b00011011]], dtype=mx.uint8),
        "w.scale": mx.array([[2.]], dtype=mx.float16),
    })
    weights, quantized = loader.load_weights(str(tmp_path), quantization="int2")
    assert quantized
    assert weights["w"].tolist() == [[0., -4., -8., 0.]]

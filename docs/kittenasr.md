# Kitten-ASR

Speech-to-text built on PyTorch. Needs nothing beyond the base install: torch and
transformers already come with the package.

- [Models](#models)
- [Loading a model](#loading-a-model)
- [Transcribing](#modeltranscribeaudio-context-languagenone-max_chunk_sec3000)
- [Running with vLLM](#running-with-vllm)
- [Running with MLX (Apple silicon)](#running-with-mlx-apple-silicon)
- [Detailed results](#modeltranscribe_detailed)
- [Long audio](#long-audio)
- [Quantized checkpoints](#quantized-checkpoints)
- [Languages](#modelsupported_languages)

## Models

| Model | Parameters | Size | Output | Download |
|---|---|---|---|---|
| kitten-asr-tiny | 470M | 900 MB | Plain text | [KittenML/kitten-asr-tiny](https://huggingface.co/KittenML/kitten-asr-tiny) |
| kitten-asr-small-enhanced | 780M | 1.5 GB | Enriched markup | [KittenML/kitten-asr-small-enhanced](https://huggingface.co/KittenML/kitten-asr-small-enhanced) |
| kitten-asr-medium-enhanced | 2.0B | 4.1 GB | Enriched markup | [KittenML/kitten-asr-medium-enhanced](https://huggingface.co/KittenML/kitten-asr-medium-enhanced) |

These preview checkpoints transcribe English well, and handle French, German, Spanish, Italian,
Dutch, Polish, Portuguese, and Russian. Languages in other scripts -- Arabic, Chinese, Hindi,
Japanese, Korean -- are not usable yet.

For what the enhanced models add, see [Enriched output](enriched-output.md).

## Loading a model

`KittenASR(model_name, cache_dir=None, device=None, dtype=None, max_new_tokens=448,
max_batch_size=8, enriched=None, backend="torch", vllm_options=None, quantization=None)`

Load a model from Hugging Face Hub or from a local directory.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model_name` | `str` | `"KittenML/kitten-asr-tiny"` | Hugging Face repository ID, or a path to a local model directory |
| `cache_dir` | `str` | `None` | Local directory for caching downloaded model files |
| `device` | `str` | `None` | Torch device. Defaults to CUDA when available, otherwise CPU. With `backend="mlx"`, `"gpu"` or `"cpu"` |
| `dtype` | `torch.dtype` | `None` | Weight dtype. Defaults to bfloat16 on CUDA and float32 on CPU, and to bfloat16 on MLX |
| `max_new_tokens` | `int` | `448` | Generation cap per audio chunk |
| `max_batch_size` | `int` | `8` | How many chunks to run through the model at once |
| `enriched` | `bool` | `None` | Whether the checkpoint emits enriched markup. Inferred from the model name by default |
| `backend` | `str` | `"torch"` | `"torch"` for PyTorch inference, `"vllm"` for CUDA GPU inference, `"mlx"` for the Apple-silicon GPU, or `"auto"` for MLX on a Mac that has it and PyTorch elsewhere |
| `vllm_options` | `dict` | `None` | Optional vLLM engine settings, described below |
| `quantization` | `str` | `None` | [Quantized build](#quantized-checkpoints) of Tiny (`"int8"`, `"int4"` or `"int2"`) or either enhanced model (`"int8"` or `"int4"`) |

After loading, `model.quantized` says whether the checkpoint shipped packed low-bit weights,
and `model.enriched` whether it emits markup.

## `model.transcribe(audio, context="", language=None, max_chunk_sec=300.0)`

Transcribe audio and return the text. Returns a list of strings when `audio` is a list,
otherwise a single string.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `audio` | `str \| tuple \| list` | -- | File path, URL, base64 audio string, `(waveform, sample_rate)` tuple, or a list of any of those |
| `context` | `str \| list` | `""` | Prompt biasing the transcription, e.g. names or jargon likely to appear |
| `language` | `str \| list` | `None` | Force the output language instead of detecting it |
| `max_chunk_sec` | `float` | `300.0` | Longer audio is split into chunks of at most this many seconds |

```python
model.transcribe("meeting.wav", context="Attendees: Aparna, Bruno, Kiki.")
model.transcribe(["a.wav", "b.wav"], language="English")
```

Audio is resampled to 16 kHz mono automatically, whatever the source rate or channel count.
`context` and `language` are broadcast over a batch when given as a scalar, or supplied
per-item as a list.

On the enhanced checkpoints, `context` is the reference transcript rather than a free-form
biasing prompt -- see [Enriched output](enriched-output.md).

## `model.transcribe_detailed`

Takes the same arguments as `transcribe` and always returns a list of `Transcription` objects,
one per input audio.

```python
result = model.transcribe_detailed("meeting.wav")[0]
print(result.language, result.text)
```

| Attribute | Type | Description |
|---|---|---|
| `text` | `str` | The transcribed text, markup stripped |
| `language` | `str` | Detected or forced language, e.g. `"English"` |
| `enriched_text` | `str` | Raw output with markup (enriched checkpoints only) |
| `accent` | `str \| None` | Accent the model reported (enriched only) |
| `emotions` | `list[dict]` | Emotion spans (enriched only) |
| `delivery` | `list[dict]` | Delivery spans (enriched only) |
| `word_annotations` | `list[dict]` | Per-word annotations (enriched only) |
| `reference_transcript` | `str \| None` | Transcript decoding was conditioned on (enriched only) |

`Transcription.to_dict()` serializes to the enriched-transcription JSON schema, and
`str(result)` is the text.

## `model.transcribe_file(audio_path, **kwargs)`

Alias for `transcribe` on a single file.

## Running with vLLM

Install the optional backend on Linux with a CUDA GPU:

```bash
pip install 'kittenml[vllm]'
```

```python
from kittenml import KittenASR

def main():
    model = KittenASR("KittenML/kitten-asr-tiny", backend="vllm")
    print(model.transcribe(["speech.wav", "meeting.wav"]))

if __name__ == "__main__":
    main()
```

Keep the main guard because vLLM starts a worker process. All three
checkpoints use vLLM's native Qwen3-ASR implementation with their existing Hugging Face
weights; no checkpoint conversion is needed. `cache_dir` controls the download cache.
The same transcription methods, language/context arguments, chunking, and enriched result
format work with either backend. Decoding is greedy; small numerical differences between
engines can change the transcript.

`dtype` accepts `torch.bfloat16`, `torch.float16`, or `torch.float32`. When omitted, vLLM
uses bfloat16 if the GPU supports it, otherwise float16. Select GPUs using
`CUDA_VISIBLE_DEVICES`, leaving `device` unset or set to `"cuda"`.

Tune engine settings through `vllm_options`:

```python
model = KittenASR(
    "KittenML/kitten-asr-small-enhanced",
    backend="vllm",
    vllm_options={"gpu_memory_utilization": 0.4, "max_num_seqs": 4},
)
```

Defaults are `gpu_memory_utilization=0.25`, `max_model_len=8192`, and `max_num_seqs=8`.
Other accepted options are `tensor_parallel_size`, `enforce_eager`,
`max_num_batched_tokens`, `kv_cache_memory_bytes`, `enable_prefix_caching`, and `seed`.
`max_batch_size` controls how many audio chunks each call submits; `max_num_seqs` controls
vLLM's concurrent requests. The context window must fit the prompt, audio tokens, and
`max_new_tokens`; reduce `max_chunk_sec` or increase `max_model_len` for longer recordings.
Setting `enforce_eager=True` skips compilation and CUDA graph capture at startup.

The packed low-bit checkpoint format described below is supported by the PyTorch and MLX
backends only. The vLLM backend uses full-precision checkpoint weights.

## Running with MLX (Apple silicon)

On a Mac, the PyTorch backend runs on the CPU. The MLX backend runs the audio
encoder and the decoder on the GPU:

```bash
pip install 'kittenml[mlx]'
```

```python
from kittenml import KittenASR

model = KittenASR("KittenML/kitten-asr-small-enhanced", backend="mlx")
print(model.transcribe("speech.wav"))
```

`backend="auto"` selects MLX on an Apple-silicon Mac with `mlx` installed, and PyTorch
everywhere else. The transcription methods, chunking, prompting and enriched output are the
same code the other backends use, and decoding is greedy as it is on the other backends.
This backend does not import torch.

The int8 and int4 builds **stay packed in memory** here. Their weights are affine
quantized per group, which is MLX's own quantized format, so they are multiplied in place by
MLX's quantized kernels instead of being expanded to bfloat16. `quantization="int4"`
therefore cuts memory as well as download size, about 4x for the weights. The conv kernels of
the audio front end expand at load. Tiny int2 uses rotated codebooks, so MLX expands
all of its weights to the requested dtype at load.

`dtype` is `"bfloat16"` (default), `"float16"` or `"float32"`. A `torch.dtype` is accepted too.
`device="cpu"` runs MLX on the CPU, which is much slower than the GPU and is mainly useful
for testing.

The audio encoder attends within windows of `n_window_infer` mel frames (8 s for these
checkpoints), as the flash-attention and vLLM paths do. For audio longer than one window the
PyTorch backend's default sdpa attention attends across the whole clip, so its transcripts of
long audio can differ slightly from the MLX and vLLM backends.

## Long audio

Recordings longer than `max_chunk_sec` are split before inference. The split point is chosen at
the lowest-energy position within a few seconds of the target, so it tends to land in a pause
rather than mid-word, and the chunks reproduce the original audio exactly with no gaps or
overlaps. Per-chunk transcripts are concatenated on the way out.

Lower `max_chunk_sec` if you are tight on memory, and raise it to give the model more context
per chunk. For a recording that switches language between chunks, `language` comes back as a
comma-separated list in the order the languages appear.

## Quantized checkpoints

Select a build with `quantization`. Each build lives in a subfolder of the same name
and shares the config and tokenizer at the repository root.

```python
model = KittenASR("KittenML/kitten-asr-tiny", quantization="int2")
print(model.transcribe("speech.wav"))
```

| Model | bf16 | int8 | int4 | int2 |
|---|---|---|---|---|
| kitten-asr-tiny | 900 MB | 474 MB | 251 MB | 134 MB |
| kitten-asr-small-enhanced | 1.5 GB | 785 MB | 417 MB | — |
| kitten-asr-medium-enhanced | 4.1 GB | 2.0 GB | 1.1 GB | — |

PyTorch expands all packed builds at load time to bfloat16 on CUDA or float32 on CPU
by default. On [MLX](#running-with-mlx-apple-silicon), int4 and int8 also reduce memory
use. vLLM requires full-precision weights.

Tiny int8 uses GPTQ with one scale and zero point per output row. Tiny int4 uses
affine quantization in groups of 128. Tiny int2 uses 2-bit codebook
indices for 92.4% of parameters and 4-bit indices for selected audio convolutions,
projections and attention weights. The loader looks up the values, scales each group
of 128 and applies the inverse Walsh-Hadamard transform. Both backends expand this build
to dense weights.

### Enhanced model accuracy

Measured on 1000 held-out emotive and accented clips against the full-precision model:

| Build | WER vs reference | Tag F1 vs bf16 | Same accent as bf16 |
|---|---|---|---|
| small bf16 | 12.29% | -- | -- |
| small int8 | 12.37% | 0.950 | 98.4% |
| small int4 | 12.55% | 0.875 | 96.4% |
| medium bf16 | 11.03% | -- | -- |
| medium int8 | 11.05% | 0.933 | 99.5% |
| medium int4 | 11.22% | 0.882 | 98.9% |

For reference, the bf16 model run at a different batch size agrees with itself at a tag F1 of
about 0.96, since greedy decoding is not bit-exact across batch shapes. int8 is close to the
original. int4 keeps the words but changes the markup more often -- usually which emotion or
delivery tag is chosen, emphasis strength, or pause length -- and is weakest on accented
speech, so prefer int8 or medium int4 when the accent label matters.

The int8 builds are GPTQ with one scale and zero point per output row. The int4 builds are
GPTQ with a group size of 128, followed by quantization-aware distillation from the
full-precision model. Everything except norms and biases is quantized, including the audio
encoder and the token embedding. That embedding is tied to `lm_head`, so it is stored once
and the loader re-ties it.

### Checkpoint files

Each build contains `quantized.safetensors` and `quant_meta.json`. The metadata describes
each tensor and includes its codebook for Tiny int2. A checkpoint that keeps these two files
at its root instead of `model.safetensors` loads without `quantization`. After loading,
`model.quantized` is `True`.

## `model.supported_languages`

Returns the language names accepted by the `language` argument. This is the full list the
architecture understands, which is wider than what the current preview checkpoints transcribe
well -- see [Models](#models) above.

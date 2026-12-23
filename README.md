# Kitten-TTS



<p align="center">
  <img alt="Kitten TTS" src="https://raw.githubusercontent.com/KittenML/KittenTTS/main/assets/KittenML_banner.png" />
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/KittenML/KittenTTS-Demo"><img src="https://img.shields.io/badge/Demo-Hugging%20Face%20Spaces-orange" alt="Hugging Face Demo"></a>
  <a href="https://discord.com/invite/VJ86W4SURW"><img src="https://img.shields.io/badge/Discord-Join%20Community-5865F2?logo=discord&logoColor=white" alt="Discord"></a>
  <a href="https://kittenml.com"><img src="https://img.shields.io/badge/Website-kittenml.com-blue" alt="Website"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-green.svg" alt="License"></a>
</p>

> ## **New:** Hosted Kitten-TTS and Kitten-ASR API available at [platform.kittenml.com](https://platform.kittenml.com/)

**Frontier Open-source Speech Models from KittenML**, in one package. Kitten-TTS turns text into speech, with models from 4 MB to 1.7B parameters. Kitten-ASR turns speech into text, and its enhanced models also transcribe how the words were said: emotion, delivery, emphasis and accent.


| | Model | Parameters | Size | What it does |
|---|---|---|---|---|
| **Text to speech** | [Kitten-TTS 2 Pico](https://huggingface.co/KittenML/kitten-tts-2-pico) | 7M | 4 MB per language | 8 languages. Faster than realtime on a single smartphone CPU thread, with 40–50 MB of peak memory |
| | [Kitten-TTS 2 Nano](https://huggingface.co/KittenML/kitten-tts-2-nano) | 17M | 8.8 MB per language | 8 languages, with better voice quality than Pico |
| | [Kitten-TTS 2 Mini](https://huggingface.co/KittenML/kitten-tts-2-mini) | 82M | 48 MB | 16 languages |
| | [Kitten-TTS 2 Ternary](https://huggingface.co/KittenML/kitten-tts-2) | 1.7B | 492 MB | World's First 1-bit TTS model. 20+ languages, zero-shot voice cloning and expression control. Realtime on CPUs and consumer GPUs |
| **Speech to text** | [Kitten-ASR Tiny](https://huggingface.co/KittenML/kitten-asr-tiny) | 470M | 900 MB (474 MB int8, 251 MB int4, 134 MB int2) | Plain transcription |
| | [Kitten-ASR Small Enhanced](https://huggingface.co/KittenML/kitten-asr-small-enhanced) | 780M | 1.5 GB (417 MB int4) | Transcription plus **emotion, delivery, emphasis, pauses, and accent** |
| | [Kitten-ASR Medium Enhanced](https://huggingface.co/KittenML/kitten-asr-medium-enhanced) | 2.0B | 4.1 GB (1.1 GB int4) | The same annotations from a larger model. **Highest Quality **  |
 
The enhanced ASR models write the delivery into the transcript:
 
The library also includes our existing [**lightweight V0.8 models**](docs/onnx-models.md). Both model families load through the same `KittenTTS(...)` constructor.


**Commercial support is available.** For integration assistance, custom voices, or enterprise licensing, [contact us](https://docs.google.com/forms/d/e/1FAIpQLSc49erSr7jmh3H2yeqH4oZyRRuXm0ROuQdOgWguTzx6SMdUnQ/viewform?usp=preview).

<img   alt="5325cae7-e2e1-4aad-8d53-caf93a268b36" src="https://raw.githubusercontent.com/KittenML/KittenTTS/main/assets/kitten_tts_2_features.png" />



## Table of Contents

- [Features](#features)
- [Available Models](#available-models)
- [Demo](#demo)
- [Quick Start](#quick-start)
- [Voice cloning](#voice-cloning)
- [Expression controls](#expression-controls)
- [Running on CPU](#running-on-cpu)
- [Running on a Mac](#running-on-a-mac)
- [Running with vLLM](#running-with-vllm)
- [Long text and streaming](#long-text-and-streaming)
- [Kitten-ASR](#kitten-asr)
- [Documentation](#documentation)
- [System Requirements](#system-requirements)
- [Commercial Support](#commercial-support)
- [Community and Support](#community-and-support)
- [License](#license)

## Features

- **Voice cloning** -- Clone any speaker from 5-30 seconds of audio, no fine-tuning
- **115 built-in voices** -- Including the eight from KittenTTS 0.8
- **Multilingual** -- 20 languages: English, Arabic, Chinese, French, German, Hindi, Italian, Portuguese, Russian, Spanish, Japanese, Korean, Turkish, Dutch, Swedish, Danish, Finnish, Swahili, Greek, Hebrew
- **Expression control** -- `[emotion]` tags, inline `<event>` tags, and `(((emphasis)))` spans
- **Decoding presets** -- Trade stability against expressiveness per request
- **Long-form text** -- Sentence-aware chunking with seamless joins
- **Text preprocessing** -- Numbers, currencies, dates, units and abbreviations expanded automatically
- **24 kHz output** -- High-quality audio at a standard sample rate
- **Runs without a GPU**
- **Runs real time on a CPU** -- Check [Running on CPU](#running-on-cpu)
- **Optimized C++ inference for CPU** -- Our fork of [llama.cpp](https://github.com/KittenML/kitten-tts-2-cpp)
- **Several times realtime on Apple silicon** -- Check [Running on a Mac](#running-on-a-mac)




## Available Models

**KittenTTS 2** -- speech language model:

| Model | Parameters | Size | Voices | Download |
|---|---|---|---|---|
| kitten-tts-2 | 1.7B | 492 MB | 115 + cloning | [KittenML/kitten-tts-2](https://huggingface.co/KittenML/kitten-tts-2) |

**KittenTTS 2 nano / pico / mini** -- small multilingual models: int8 or int4 ONNX for CPU, or the float32 weights in PyTorch ([docs](docs/kitten-tts-2-tiny.md)):

| Model | Parameters | Size (int8) | Size (int4) | Languages | Download |
|---|---|---|---|---|---|
| kitten-tts-2-mini | 82M | 83 MB | 47 MB | 16 | [KittenML/kitten-tts-2-mini](https://huggingface.co/KittenML/kitten-tts-2-mini) |
| kitten-tts-2-nano | 17M | 17 MB per language | 8.8 MB per language | 8 | [KittenML/kitten-tts-2-nano](https://huggingface.co/KittenML/kitten-tts-2-nano) |
| kitten-tts-2-pico | 7M | 8 MB per language | 4 MB per language | 8 | [KittenML/kitten-tts-2-pico](https://huggingface.co/KittenML/kitten-tts-2-pico) |

```python
m = KittenTTS("KittenML/kitten-tts-2-nano")                    # ONNX, int8
m = KittenTTS("KittenML/kitten-tts-2-pico", weights="int4")    # ONNX, int4: 4 MB per language
audio = m.generate("Guten Morgen.", voice="Paul")              # a German voice
m = KittenTTS("KittenML/kitten-tts-2-nano", backend="torch")   # PyTorch, float32
```

**Lightweight ONNX** -- runs on CPU, no GPU required:

| Model | Parameters | Size | Download |
|---|---|---|---|
| kitten-tts-mini | 80M | 80 MB | [KittenML/kitten-tts-mini-0.8](https://huggingface.co/KittenML/kitten-tts-mini-0.8) |
| kitten-tts-micro | 40M | 41 MB | [KittenML/kitten-tts-micro-0.8](https://huggingface.co/KittenML/kitten-tts-micro-0.8) |
| kitten-tts-nano | 15M | 56 MB | [KittenML/kitten-tts-nano-0.8](https://huggingface.co/KittenML/kitten-tts-nano-0.8-fp32) |
| kitten-tts-nano (int8) | 15M | 25 MB | [KittenML/kitten-tts-nano-0.8-int8](https://huggingface.co/KittenML/kitten-tts-nano-0.8-int8) |


### Performance Comparison

Real-world performance on Apple M2 Ultra (24 cores):

| Model | Parameters | Disk Size | RTF* | Memory** | Speed | Best For |
|-------|-----------|-----------|------|----------|-------|----------|
| **kitten-tts-mini** | 80M | 80 MB | 0.19x | ~180 MB | 5x real-time | High-quality audiobooks, podcasts |
| **kitten-tts-micro** | 40M | 41 MB | 0.10x | ~160 MB | 10x real-time | General use, summaries, articles |
| **kitten-tts-nano** | 15M | 56 MB | 0.03x | ~145 MB | 34x real-time | Quick responses, notifications |

\* RTF = Real-Time Factor (lower is faster). 0.03x means generating 1 second of audio takes 0.03 seconds.  
\*\* Memory usage beyond base requirements; actual usage may vary with text length.

### Which Model Should I Use?

- **For fastest generation:** Use `nano` — generates audio 34x faster than real-time with good quality
- **For balanced performance:** Use `micro` — recommended for most use cases, 10x real-time
- **For best quality:** Use `mini` — highest fidelity audio, still 5x faster than real-time

All models run efficiently on CPU without requiring a GPU. Performance scales with CPU cores and speed.

### Performance Notes

- All measurements taken on Apple M2 Ultra (24 cores, macOS)
- RTF varies slightly with text complexity and length
- Memory usage is approximate and depends on text being processed
- Your mileage may vary on different hardware; contributions of benchmarks welcome


## Demo


https://github.com/user-attachments/assets/c42c236b-7b7d-41d6-944b-7527a5f30626








### Try it online

Try Kitten TTS directly in your browser on [KittenML Platform](https://platform.kittenml.com).

Or run the Gradio demo locally: `pip install kittenml gradio`, then `python gradio_demo.py`.

## Quick Start

### Prerequisites

- Python 3.10 or later
- A CUDA GPU with roughly 8 GB free, or a CPU with about 6 GB of RAM
- About 2 GB of disk space for the model and audio decoder, plus Python dependencies

### Installation

```bash
pip install kittenml
```

For NVIDIA GPU support, use a [PyTorch CUDA build](https://pytorch.org/get-started/locally/)
compatible with your driver. If PyTorch reports a missing Visual C++ runtime on Windows,
install [Microsoft's runtime](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist).

Voice cloning is included, and no Hugging Face login is needed. It also pulls the small ONNX
runtime, so the [lightweight models](docs/onnx-models.md) work from the same install.

### Basic usage

```python
from kittenml import KittenTTS
import soundfile as sf

m = KittenTTS("KittenML/kitten-tts-2")

audio = m.generate("Hi! umm.. how are you, I guess?  .. uh.. nice to meet you??",
                   voice="WeatherPresenterCheerful")
sf.write("output.wav", audio, m.sample_rate)
```
> To run Kitten-TTS 2 on a CPU, please refer to  [Running on CPU](#running-on-cpu)

`m.available_voices` lists all 115 built-in voices, described in
[voices and expression](docs/voices-and-expression.md). Bella, Jasper, Luna, Bruno, Rosie, Hugo,
Kiki and Leo are the same speakers as in KittenTTS 0.8, so code written against the ONNX models
keeps working.

The weights come in two sizes. The default is 954 MB and lossless; `weights="emb4"` is 492 MB
because it quantises the token embedding, which costs a little quality. Only the one you ask for
is downloaded.

```python
m = KittenTTS("KittenML/kitten-tts-2", weights="emb4")   # half the download
```

```python
# Trade stability against expressiveness
audio = m.generate("Hello, world.", voice="Matthew", preset="expressive")

# Save directly to a file
m.generate_to_file("Hello, world.", "output.wav", voice="Bruno")
```

## Voice cloning

Pass `reference=` instead of `voice=` — same method, the recording just replaces the built-in
speaker. Give it 5-30 seconds of a single speaker. The transcript is part of the prompt, but you
do not have to type it; Whisper fills it in when omitted.

```python
audio = m.generate("This is my own voice, cloned.", reference="my_voice.wav")

# Supplying the transcript skips the Whisper pass
audio = m.generate("This is my own voice.", reference="my_voice.wav",
                   reference_text="what is actually said in the clip")
```

The reference feeds the model by two independent routes -- a speaker embedding through the
model's projection head, and the clip itself as codec tokens in the prompt -- so identity
survives even when one route is weak.

Measured on the built-in voices: a generated clip scores 0.49-0.72 speaker similarity against its
own reference and 0.01-0.18 against the other 37, and cloning an unseen recording scores 0.81
against that recording.

## Expression controls

> **Beta.** Emotion control steers delivery rather than guaranteeing it, and the effect varies
> by voice and by sentence.

```python
audio = m.generate(
    "[joyful] We actually won the grant <laugh> I can (((hardly))) believe it!",
    voice="Kiki",
    preset="expressive",
)
```

A leading `[emotion]` tag, inline `<event>` tags and `(((emphasis)))` spans reach the model as
markup rather than being spoken, and automatically enable its expression conditioning. Ten
emotions and ten vocal events are recognised -- see
[voices and expression](docs/voices-and-expression.md) for the full lists and what is not
covered.

## Running on CPU

Kitten-TTS 2 runs on CPU out of the box — `device` is auto-detected — but the fastest way is
[kitten-tts-2-cpp](https://github.com/KittenML/kitten-tts-2-cpp), our llama.cpp fork. It reads
the GGUF weights in the model repository's `cpp/` directory. You can use the Python bindings too:

```
pip install kitten_tts_cpp
```

```python
from kitten_tts_cpp import KittenTTS

model = KittenTTS("KittenML/kitten-tts-2", decoder="student_w4", threads=8)
model.generate_to_file("One day, a little girl named Lily found a needle in her room.", "hello.wav", voice="Bruno")
print(model.last_report)  # Generation timings and token IDs.
```

> Kitten-TTS 2 C++ is in beta. Please report any issues you encounter.

## Running on a Mac

On an Apple-silicon Mac, install the optional MLX backend and select it:

```bash
pip install "kittenml[mlx]"
```

```python
from kittenml import KittenTTS

m = KittenTTS("KittenML/kitten-tts-2", backend="mlx")
m.generate_to_file("One day, a little girl named Lily found a needle in her room.",
                   "hello.wav", voice="Bruno")
```

See the [MLX guide](docs/mlx.md) for benchmarks and the full details.

Kitten-ASR runs on the Mac GPU the same way: `KittenASR("KittenML/kitten-asr-small-enhanced", backend="mlx")`. See [ASR with MLX](docs/kittenasr.md#running-with-mlx-apple-silicon).

## Running with vLLM

For GPU inference on Linux or WSL2, install the optional backend. The NVIDIA install below
requires driver 580 or newer, a C compiler and Python development headers. For older drivers,
AMD GPUs and hardware compatibility, see the [vLLM guide](docs/vllm.md).

```bash
pip install "kittenml[vllm]"
```

Save this as `vllm_hello.py` and run `python vllm_hello.py`:

```python
from kittenml import KittenTTS

def main():
    m = KittenTTS("KittenML/kitten-tts-2", backend="vllm",
                  vllm_options={"quantization": "w4a16"})
    m.generate_to_file("Hello there.", "vllm_output.wav", voice="Bruno")
    print("Saved vllm_output.wav")

if __name__ == "__main__":
    main()
```

Keep the main guard: vLLM starts a worker process. The first start downloads weights and compiles
kernels. The example uses [4-bit weights](docs/vllm.md#4-bit-weights); settings adjust automatically
on [small GPUs](docs/vllm.md#small-gpus). See the [vLLM guide](docs/vllm.md) for options and
[benchmarks](docs/vllm.md#benchmarks) for performance.


## Long text and streaming

Long input is split on sentence boundaries and synthesized chunk by chunk, then joined with
silence trimming and short edge fades so the seams are inaudible. This is automatic: the model is
reliable on short inputs but truncates or drifts into repetition when asked for a whole script in
one pass.

To start playing before the whole thing is ready, stream it:

```python
for chunk in m.generate_stream(long_text, voice="Luna"):
    play(chunk)          # each chunk is a numpy array at m.sample_rate
```

It takes the same arguments as `generate`, so `reference=` streams a cloned voice too.

Streaming is **chunk-level, not token-level**: a chunk is generated and vocoded in full before it
is yielded, so the first chunk still costs its own generation time.

Two consequences worth knowing:

- **Short text does not stream.** Input that fits in one chunk (under roughly 380 characters,
  and short trailing pieces get merged into their neighbour) yields exactly one chunk, so
  `generate_stream` behaves like `generate`.
- **Chunks are yielded raw.** `generate` post-processes the seams -- trimming each segment's edge
  silence, adding short fades and one consistent pause -- which a streaming caller cannot do
  without waiting for the next chunk. Concatenating streamed chunks directly gives slightly
  rougher joins than `generate` on the same text.

## Kitten-ASR

Kitten-ASR transcribes audio using PyTorch and is included in the base `pip install kittenml`
installation. It runs on CUDA when available, or on CPU; pass `device="cpu"` to select CPU
explicitly.

For GPU batching with vLLM, install `pip install 'kittenml[vllm]'` and select
`KittenASR("KittenML/kitten-asr-tiny", backend="vllm")` on Linux with a CUDA GPU.
See [ASR with vLLM](docs/kittenasr.md#running-with-vllm) for a complete example and engine settings.

On an Apple-silicon Mac, install `pip install 'kittenml[mlx]'` and pass `backend="mlx"` to run on the GPU, about 5x faster than
the CPU (9x with `quantization="int4"`, which also stays 4-bit in memory). See [ASR with MLX](docs/kittenasr.md#running-with-mlx-apple-silicon).

| Model | Parameters | Download size | Output |
|---|---|---|---|
| [kitten-asr-tiny](https://huggingface.co/KittenML/kitten-asr-tiny) | 470M | 900 MB (474 MB int8, 251 MB int4, 134 MB int2) | Plain text |
| [kitten-asr-small-enhanced](https://huggingface.co/KittenML/kitten-asr-small-enhanced) | 780M | 1.5 GB | Text with emotion, delivery, emphasis, and accent annotations |
| [kitten-asr-medium-enhanced](https://huggingface.co/KittenML/kitten-asr-medium-enhanced) | 2.0B | 4.1 GB | Same annotations as small-enhanced, from a larger model |

```python
from kittenml import KittenASR

asr = KittenASR("KittenML/kitten-asr-tiny")
print(asr.transcribe("speech.wav"))

# Get the detected language alongside the transcript.
result = asr.transcribe_detailed("speech.wav")[0]
print(result.language, result.text)
```

Inputs can be file paths, URLs, `(waveform, sample_rate)` tuples, or a list for batch
transcription. Audio is converted to 16 kHz mono automatically, and long recordings are split
into chunks before inference. Use `language="English"` to force a language, or `context` to
provide names and terminology for the plain model.

The enhanced models return clean text plus annotations. Swap in
`KittenML/kitten-asr-medium-enhanced` for the larger model; the API is the same:

```python
asr = KittenASR("KittenML/kitten-asr-small-enhanced")
result = asr.transcribe_detailed("speech.wav")[0]
print(result.text)
print(result.emotions, result.delivery, result.accent)
print(result.word_annotations)
```

For a smaller download, use `KittenASR("KittenML/kitten-asr-tiny", quantization="int2")`
or select `"int4"` or `"int8"`. Both enhanced models support `"int8"` and `"int4"`.
See [quantized checkpoints](docs/kittenasr.md#quantized-checkpoints) for sizes and memory use.

For the enhanced models, `context` supplies a reference transcript. These preview checkpoints
focus on English and several European languages; see the [ASR guide](docs/kittenasr.md) for
language coverage, batching, and long-audio options, and [enriched output](docs/enriched-output.md)
for the annotation format. A fuller example is in [example_asr.py](example_asr.py).

## Documentation

| | |
|---|---|
| [API reference](docs/api.md) | Every argument to `generate`, streaming, and the advanced knobs |
| [Voices and expression](docs/voices-and-expression.md) | The built-in voices, languages, emotion and vocal-event tags |
| [Decoders](docs/decoders.md) | How audio is decoded, and the smaller quantised decoders |
| [Text normalization](docs/text-normalization.md) | How written text becomes spoken text |
| [Architecture](docs/architecture.md) | What the model is, package layout, vendored components |
| [Docker](docs/docker.md) | Run a basic OpenAI-compatible speech API, with voice cloning, in a container |
| [Lightweight ONNX models](docs/onnx-models.md) | The CPU models, 15M-80M parameters, and their API |
| [MLX on Apple silicon](docs/mlx.md) | The optional Mac GPU backend, and why it is faster |
| [Kitten-ASR](docs/kittenasr.md) | Speech-to-text: models, API, and long-audio handling |
| [Enriched output](docs/enriched-output.md) | Emotion, delivery, emphasis and accent from the enhanced ASR model |

## System Requirements

**KittenTTS 2**

- **Operating system:** Linux, Windows or Mac
- **Python:** 3.10 or later


A virtual environment (conda, venv, or similar) is recommended to avoid dependency conflicts.


## Commercial Support

We offer commercial support for teams integrating Kitten TTS into their products. This includes integration assistance, custom voice development, and enterprise licensing.

[Contact us](https://docs.google.com/forms/d/e/1FAIpQLSc49erSr7jmh3H2yeqH4oZyRRuXm0ROuQdOgWguTzx6SMdUnQ/viewform?usp=preview) or email info@stellonlabs.com to discuss your requirements.

## Community and Support

- **Discord:** [Join the community](https://discord.com/invite/VJ86W4SURW)
- **Website:** [kittenml.com](https://kittenml.com)
- **Custom support:** [Request form](https://docs.google.com/forms/d/e/1FAIpQLSc49erSr7jmh3H2yeqH4oZyRRuXm0ROuQdOgWguTzx6SMdUnQ/viewform?usp=preview)
- **Email:** info@stellonlabs.com
- **Issues:** [GitHub Issues](https://github.com/KittenML/KittenTTS/issues)

## License

This project is licensed under the [Apache License 2.0](LICENSE). That covers the code in this
repository.

**The models are licensed separately and their terms may differ.** Each model repository carries
its own licensing, so check the one you intend to use before relying on it — do not assume the
code's license extends to the weights.

KittenTTS 2 is released under the
[Stellon Labs Community License](https://huggingface.co/KittenML/kitten-tts-2/blob/main/LICENSE.md)

KiittenASR is post-trained from [Qwen3-ASR](https://github.com/qwenlm/qwen3-asr) 

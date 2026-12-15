import argparse
import datetime
import io
import sys


def run(*, model: str, voice: str | None, output: str, text: str, speed: float | None = None) -> datetime.timedelta:
    from kittenml import KittenTTS
    import soundfile as sf

    m = KittenTTS(model)
    t0 = datetime.datetime.now()
    kwargs = {}
    if voice:
        kwargs["voice"] = voice
    if speed is not None:
        kwargs["speed"] = speed
    audio = m.generate(text, **kwargs)
    sample_rate = getattr(m, "sample_rate", 24000)
    if output == "-":
        # sf requires a seekable buffer for writing.
        bio = io.BytesIO()
        sf.write(bio, audio, sample_rate, format="WAV", subtype="PCM_16")
        sys.stdout.buffer.write(bio.getvalue())
    else:
        sf.write(output, audio, sample_rate)
    t1 = datetime.datetime.now()
    return t1 - t0


def main() -> None:
    ap = argparse.ArgumentParser(prog="kittentts", description="Run Kitten TTS model")
    ap.add_argument("--model", default="KittenML/kitten-tts-nano-0.8", help="Model to use")
    ap.add_argument("--text", required=True, help="Text to synthesize")
    ap.add_argument("--voice", default=None, help="Voice to use (default: the model's default voice)")
    ap.add_argument("--speed", type=float, default=None, help="Speech speed (1.0 = normal; not supported by all models)")
    ap.add_argument("--output", help="Output audio file (- for stdout; use with care)")

    args = ap.parse_args()

    if not args.output:
        ts = datetime.datetime.now().isoformat(timespec="seconds").replace(":", "-")
        args.output = f"{args.voice or 'kittentts'}-{ts}.wav"

    gen_time = run(
        model=args.model,
        voice=args.voice,
        output=args.output,
        text=args.text,
        speed=args.speed,
    )
    print(f"Generated audio in {gen_time}, saved to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()

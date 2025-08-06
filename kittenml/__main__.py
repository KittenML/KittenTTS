import argparse
import datetime


def run(*, model: str, voice: str | None, output: str, text: str) -> datetime.timedelta:
    from kittenml import KittenTTS
    import soundfile as sf

    m = KittenTTS(model)
    t0 = datetime.datetime.now()
    kwargs = {}
    if voice:
        kwargs["voice"] = voice
    audio = m.generate(text, **kwargs)
    sf.write(output, audio, getattr(m, "sample_rate", 24000))
    t1 = datetime.datetime.now()
    return t1 - t0


def main() -> None:
    ap = argparse.ArgumentParser(prog="kittentts", description="Run Kitten TTS model")
    ap.add_argument("--model", default="KittenML/kitten-tts-nano-0.8", help="Model to use")
    ap.add_argument("--text", required=True, help="Text to synthesize")
    ap.add_argument("--voice", default=None, help="Voice to use (default: the model's default voice)")
    ap.add_argument("--output", help="Output audio file")

    args = ap.parse_args()

    if not args.output:
        ts = datetime.datetime.now().isoformat(timespec="seconds").replace(":", "-")
        args.output = f"{args.voice or 'kittentts'}-{ts}.wav"

    gen_time = run(
        model=args.model,
        voice=args.voice,
        output=args.output,
        text=args.text,
    )
    print(f"Generated audio in {gen_time}, saved to {args.output}")


if __name__ == "__main__":
    main()

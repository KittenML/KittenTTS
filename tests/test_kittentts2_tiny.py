"""KittenTTS 2 nano / pico / mini: voice resolution, tokens and chunk post-processing without a model,
and, when KITTEN_TTS2_TINY_REPO points at a local repository (e.g. a kitten-tts-2-nano checkout), synthesis."""

import json
import os

import numpy as np
import pytest

from kittenml.kittentts2_tiny.frontend.tts_norm import normalize
from kittenml.kittentts2_tiny.model import END_TOKEN, KittenTTS2Tiny

VOCAB = {"$": 0, ",": 3, "…": 10, "h": 50, "i": 51, " ": 16}


def make_repo(tmp_path, languages=("en", "de"), int4=False, **kw):
    def entry(lang):
        e = dict(model_file=f"m_{lang}.onnx", voices=f"v_{lang}.npz")
        if int4:
            e["model_files"] = {"int8": f"m_{lang}.onnx", "int4": f"m_{lang}_int4.onnx"}
        return e
    cfg = dict(type="KITTEN2_TINY", name="test", phonemizer="v1", vocab="vocab.json", default_language="en",
               languages={lang: entry(lang) for lang in languages},
               voices={"en": [dict(key="alpha", name="Alpha"), dict(key="shared", name="Shared")],
                       "de": [dict(key="anna", name="Anna", description="Female 1"), dict(key="shared", name="Shared")]})
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "vocab.json").write_text(json.dumps(VOCAB))
    for lang in languages:
        keys = [v["key"] for v in cfg["voices"][lang]]
        np.savez(tmp_path / f"v_{lang}.npz", **{k: np.full((510, 256), i, np.float32) for i, k in enumerate(keys)})
    return KittenTTS2Tiny(str(tmp_path), **kw)


def test_voice_resolution(tmp_path):
    m = make_repo(tmp_path)
    assert m.resolve_voice() == ("en", "alpha")
    assert m.resolve_voice(language="de") == ("de", "anna")
    assert m.resolve_voice("Anna") == ("de", "anna")              # unique name decides the language
    assert m.resolve_voice("anna") == ("de", "anna")              # any case
    assert m.resolve_voice("Female 1") == ("de", "anna")          # so does a unique description
    assert m.resolve_voice("Shared") == ("en", "shared")          # shared name: the default language wins
    assert m.resolve_voice("shared", language="de") == ("de", "shared")
    with pytest.raises(ValueError):
        m.resolve_voice("Nobody")
    with pytest.raises(ValueError):
        m.resolve_voice(language="xx")
    assert m.available_voices == {"en": ["Alpha", "Shared"], "de": ["Anna", "Shared"]}


def test_tokens(tmp_path):
    m = make_repo(tmp_path)
    # "(" and ")" become ","; symbols outside the vocab are skipped; [0] + ... + [end] + [0]
    assert m._tokens("hi (h)x") == [0, 50, 51, 16, 3, 50, 3, END_TOKEN, 0]


@pytest.mark.parametrize("text, spoken", [
    ("A $5 million deal.", "A five million dollars deal."),
    ("It raised $1.5 billion.", "It raised one point five billion dollars."),
    ("It raised £2bn.", "It raised two billion pounds."),
    ("It raised $5M.", "It raised five million dollars."),
    ("It costs $5, not $6.", "It costs five dollars, not six dollars."),
    ("It costs $12.50.", "It costs twelve dollars and fifty cents."),
    ("It costs €5.20.", "It costs five euros and twenty cents."),
    ("It costs £1.", "It costs one pound."),
    ("It costs £3.01.", "It costs three pounds and one penny."),
    ("It costs ¥1,000.", "It costs one thousand yen."),
    ("It costs 100 €.", "It costs one hundred euros."),
])
def test_money(text, spoken):
    assert normalize(text) == spoken


class FakeSession:
    """600 samples per frame of ones, durations [3, 2, ..., 2, 4]."""

    def __init__(self):
        self.feeds = None

    def run(self, _, feeds):
        self.feeds = feeds
        T = feeds["input_ids"].shape[1]
        dur = np.array([3] + [2] * (T - 2) + [4], np.int64)
        return np.ones(600 * int(dur.sum()), np.float32), dur


def test_chunk_postprocessing(tmp_path):
    m = make_repo(tmp_path)
    fake = FakeSession()
    m._sessions["m_en.onnx"] = fake
    tok_count = len(m._tokens("hi"))
    w_first = m._chunk("en", "shared", "hi", 1.0, keep_start=True)
    w_later = m._chunk("en", "shared", "hi", 1.0, keep_start=False)
    frames = 3 + 2 * (tok_count - 2) + 4
    assert len(w_first) == 600 * frames - 3 * 600                 # end token frames cut (all but one)
    assert len(w_later) == 600 * frames - 3 * 600 - 2 * 600       # and the start pause (all but one)
    assert w_first[0] == 0 and w_first[-1] == 0 and w_first[len(w_first) // 2] == 1   # fades
    # style row = token count - 1 of the voice pack; shared is pack 1 (filled with 1.0)
    assert fake.feeds["style"].shape == (1, 256) and float(fake.feeds["style"][0, 0]) == 1.0
    assert fake.feeds["speed"].dtype == np.float32


def test_backends(tmp_path):
    m = make_repo(tmp_path)
    assert m.runtime == "onnx" and m.providers is None
    calls = []
    m = KittenTTS2Tiny(str(tmp_path), backend="torch")
    assert m.runtime == "torch"
    m._torch_model = lambda lang: (lambda tok, style, speed: (calls.append((lang, len(tok), style.shape)),
                                                              FakeSession().run(None, {"input_ids": np.zeros((1, len(tok)))}))[1])
    m._chunk("en", "shared", "hi", 1.0, keep_start=True)
    assert calls == [("en", len(m._tokens("hi")), (1, 256))]
    assert KittenTTS2Tiny(str(tmp_path), backend="cuda").providers[0] == "CUDAExecutionProvider"
    assert KittenTTS2Tiny(str(tmp_path), device="cpu").providers == ["CPUExecutionProvider"]
    with pytest.raises(ValueError):
        KittenTTS2Tiny(str(tmp_path), backend="tensorflow")
    with pytest.raises(ValueError):                              # no weights_file in this repository
        KittenTTS2Tiny(str(tmp_path), backend="torch")._torch_model("en")


def test_weights(tmp_path):
    m = make_repo(tmp_path)                                       # an int8-only repository (no model_files)
    assert m.weights == "int8" and m.onnx_weights == ["int8"]
    with pytest.raises(ValueError):
        KittenTTS2Tiny(str(tmp_path), weights="int4")
    m = make_repo(tmp_path, int4=True)
    assert m.weights == "int8" and m.onnx_weights == ["int8", "int4"]
    m = KittenTTS2Tiny(str(tmp_path), weights="int4")
    fake = FakeSession()
    m._sessions["m_en_int4.onnx"] = fake                          # the int4 graph serves the language
    m._chunk("en", "shared", "hi", 1.0, keep_start=True)
    assert fake.feeds is not None
    assert KittenTTS2Tiny(str(tmp_path), backend="torch").weights == "fp32"
    with pytest.raises(ValueError):                              # PyTorch runs the float32 weights only
        KittenTTS2Tiny(str(tmp_path), backend="torch", weights="int4")
    with pytest.raises(ValueError):
        KittenTTS2Tiny(str(tmp_path), weights="int2")
    cfg = json.loads((tmp_path / "config.json").read_text())
    cfg["default_weights"] = "int4"
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    assert KittenTTS2Tiny(str(tmp_path)).weights == "int4"


def test_weights_through_entry_point(tmp_path):
    from kittenml import KittenTTS
    make_repo(tmp_path, int4=True)
    m = KittenTTS(str(tmp_path), weights="int4")
    assert isinstance(m, KittenTTS2Tiny) and m.weights == "int4"


@pytest.mark.skipif(not os.environ.get("KITTEN_TTS2_TINY_REPO"), reason="KITTEN_TTS2_TINY_REPO not set")
@pytest.mark.parametrize("backend,weights", [("onnx", "int8"), ("onnx", "int4"), ("torch", None)])
def test_synthesis_local_repo(backend, weights):
    from kittenml import KittenTTS
    m = KittenTTS(os.environ["KITTEN_TTS2_TINY_REPO"], backend=backend, weights=weights)
    assert isinstance(m, KittenTTS2Tiny) and m.runtime == backend
    if weights not in m.onnx_weights + [None]:
        pytest.skip(f"no {weights} graphs in this repository")
    lang = m.languages[0]
    text = {"en": "Hello there, this is a test.", "de": "Hallo, das ist ein Test."}.get(lang, "Hello.")
    wav = m.generate(text, language=lang)
    assert wav.dtype == np.float32 and 0.5 * m.sample_rate < len(wav) < 10 * m.sample_rate
    assert np.isfinite(wav).all() and 0.01 < np.abs(wav).max() <= 1.0
    fast = m.generate(text, language=lang, speed=1.5)
    assert len(fast) < len(wav)
    long = m.generate(" ".join([text] * 12), language=lang)       # several chunks
    assert len(long) > 5 * len(wav)

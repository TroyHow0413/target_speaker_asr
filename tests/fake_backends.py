"""Deterministic stand-ins for the speaker encoder and STT, for end-to-end tests without model downloads.

Test audio is made of pure tones. The dominant frequency decides everything:
    speaker: < 500 Hz = the target person, >= 500 Hz = someone else. The target's 300 Hz "左转" mimics a short
             command: only 0.55 similar to the long enrollment (280 Hz), but identical to enrolled 300 Hz clips.
    text:    TEXT[frequency rounded to 10 Hz]
"""
import numpy as np

from tsasr.base import SAMPLE_RATE, SpeakerEncoder, STT, Transcript
from tsasr.registry import register
from tsasr.wheelchair.kws import KwsBackend, KwsStream, register_kws

TEXT = {300: "左转", 320: "停", 340: "帮我打开窗户", 360: "turn right", 380: "好的", 400: "今天天气不错我们出去走走",
        600: "左转", 620: "停", 640: "好的", 660: "随便聊聊"}
FAIL_SPEAKER = False  # tests flip this to simulate a broken speaker backend
FAIL_LONG = False     # ... and a broken long-sentence STT
LONG_DELAY_S = 1.0    # the long-sentence STT is deliberately slow


def tone(freq: float, seconds: float, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def dominant_hz(audio: np.ndarray) -> float:
    spec = np.abs(np.fft.rfft(audio * np.hanning(audio.size)))
    return float(np.fft.rfftfreq(audio.size, 1 / SAMPLE_RATE)[int(np.argmax(spec))])


@register("speaker", "fake_tone")
class FakeSpeaker(SpeakerEncoder):
    min_seconds = 0.5

    def embed(self, audio):
        if FAIL_SPEAKER:
            raise RuntimeError("simulated speaker backend failure")
        hz = int(round(dominant_hz(audio) / 10.0)) * 10
        if hz >= 500:
            return self._norm([0.0, 1.0, 0.0])
        if hz == 300:
            return self._norm([0.55, 0.0, 0.835])
        return self._norm([1.0, 0.0, 0.0])


@register_kws("fake_tone")
class FakeKws(KwsBackend):
    """Hears "停" after 0.3 s of a 320 Hz (target) or 620 Hz (bystander) tone. Ignores the lexicon."""

    def __init__(self, lang="zh", phrases=None, **_):
        self.lang = lang

    def new_stream(self):
        return _FakeKwsStream()


class _FakeKwsStream(KwsStream):
    def __init__(self):
        self.buf = np.zeros(0, np.float32)
        self.run = 0
        self.fired = False

    def accept(self, audio):
        self.buf = np.concatenate([self.buf, audio])[-1600:]   # 100 ms window -> 10 Hz resolution
        loud = self.buf.size == 1600 and float(np.sqrt(np.mean(self.buf ** 2))) > 0.05
        hz = int(round(dominant_hz(self.buf) / 10.0)) * 10 if loud else 0
        if hz in (320, 620):
            self.run += audio.size
        else:
            self.run, self.fired = 0, False
        if self.run >= 0.3 * SAMPLE_RATE and not self.fired:
            self.fired = True
            return ["停"]
        return []


@register("stt", "fake_tone_long")
class FakeLongSTT(STT):
    """Slow "accurate" STT for the dialogue path: same text, prefixed with [long]."""

    def transcribe(self, audio, language=None):
        import time
        if FAIL_LONG:
            raise RuntimeError("simulated long STT failure")
        time.sleep(LONG_DELAY_S)
        hz = int(round(dominant_hz(audio) / 10.0)) * 10
        text = TEXT.get(hz, "")
        return Transcript(text=f"[long] {text}" if text else "", language="zh")


@register("stt", "fake_tone")
class FakeSTT(STT):
    def transcribe(self, audio, language=None):
        hz = int(round(dominant_hz(audio) / 10.0)) * 10
        text = TEXT.get(hz, "")
        return Transcript(text=text, language="en" if text.isascii() else "zh")

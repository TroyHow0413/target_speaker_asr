"""Lexicon matching + command routing. Runs with pytest, or directly: python tests/test_wheelchair_command.py"""
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from tsasr.wheelchair.command import CommandRouter  # noqa: E402
from tsasr.wheelchair.lexicon import Lexicon, LexiconError, _parse  # noqa: E402

LEX = Lexicon(str(ROOT / "lexicon.yaml"))


def intent(text, context=False):
    m = LEX.match(text, context=context)
    return m.intent if m else None


def test_exact_and_fillers():
    cases = {
        "停": "stop", "停下。": "stop", "刹车！": "stop", "停停停": "stop", "Stop!": "stop", "stop stop": "stop",
        "向左转": "turn_left", "请向左转一下": "turn_left", "左转吧": "turn_left", "Turn left, please.": "turn_left",
        "右转": "turn_right", "turn right": "turn_right",
        "前进": "forward", "go forward": "forward",
        "后退": "backward", "go back": "backward",
        "确认": "confirm", "取消": "cancel", "cancel": "cancel",
        "<|zh|><|NEUTRAL|><|Speech|>左转": "turn_left",   # SenseVoice tags
    }
    for text, want in cases.items():
        assert intent(text) == want, (text, intent(text), want)


def test_fuzzy():
    assert intent("turn lef") == "turn_left"
    assert intent("go forwards") == "forward"


def test_normal_speech_is_not_a_command():
    for text in ["you're right", "go back to the room", "I want to go left after lunch", "right",
                 "left", "go", "back", "我想向左转然后去吃饭", "今天天气不错", "左边那个人", "yes", "no", ""]:
        assert intent(text) is None, (text, intent(text))


def test_contextual_yes_no():
    assert intent("yes") is None and intent("yes", context=True) == "confirm"
    assert intent("no", context=True) == "cancel"


def test_malay_disabled_in_phase_1():
    assert intent("berhenti") is None and intent("belok kiri") is None


def test_safety_only_stop_may_skip_speaker():
    bad = {"intents": {"turn_left": {"speaker": False, "phrases": {"zh": ["左转"]}}}}
    try:
        _parse(bad)
    except LexiconError:
        return
    raise AssertionError("lexicon letting turn_left skip the speaker check was accepted")


def test_unquoted_yaml_boolean_is_rejected():
    import yaml
    try:
        _parse(yaml.safe_load("intents: {confirm: {phrases: {en: [yes]}}}"))
    except LexiconError:
        return
    raise AssertionError("unquoted yes (YAML boolean) was accepted")


def test_router():
    r = CommandRouter(LEX, speaker_threshold=0.6, ttl_ms=1000)
    now = time.time()
    ev = r.route("左转", "zh", 0.72, now - 0.4, now)
    assert ev.decision == "command" and ev.event["intent"] == "turn_left" and ev.event["speaker_match"] is True
    assert ev.event["rule"] == "turn_left.zh.左转" and ev.event["path"] == "normal" and ev.event["ttl_ms"] == 1000
    # bystander / unverified: never a command
    assert r.route("左转", "zh", 0.55, now - 0.4, now).decision == "rejected_speaker"
    rej = r.route("左转", "zh", None, now - 0.4, now)
    assert rej.decision == "rejected_speaker" and rej.event["reason"] == "speaker_unverified"
    assert rej.event["route"] == "none" and rej.event["type"] == "utterance"
    # stop needs no speaker
    st = r.route("停", "zh", None, now - 0.4, now)
    assert st.decision == "command" and st.event["intent"] == "stop" and st.event["speaker_match"] is None
    # expired
    assert r.route("左转", "zh", 0.9, now - 1.5, now).decision == "expired"
    # normal speech -> llm
    u = r.route("帮我打开窗户", "zh", 0.8, now - 2.0, now)
    assert u.decision == "utterance" and u.event["route"] == "llm" and u.event["speaker_match"] is True


def test_fast_stop_memo_and_debounce():
    from tsasr.wheelchair.kws import FastStopMemo, StopDetector, KwsBackend, KwsStream, fast_stop_event
    m = FastStopMemo()
    m.add(100.0)
    assert m.covers(99.5, 100.4) and m.covers(None, 100.2) and not m.covers(103.0, 104.0)

    class Always(KwsStream):
        def accept(self, audio):
            return ["停"]

    class B(KwsBackend):
        def new_stream(self):
            return Always()

    hits = StopDetector([B()], debounce_s=0.5).feed(np.zeros(16000, np.float32), 1000.0)  # 1 s, 50 pieces
    assert [round(h[2] - 1000.0, 2) for h in hits] == [0.02, 0.52], hits  # debounced to one per 0.5 s
    ev = fast_stop_event("zh", "停", time.time() - 0.05, 1000)
    assert ev["path"] == "fast" and ev["speaker_match"] is None and ev["t_audio_start"] is None
    assert fast_stop_event("zh", "停", time.time() - 2.0, 1000) is None  # expired


def test_hot_reload_and_bad_edit_keeps_previous():
    d = tempfile.mkdtemp()
    try:
        p = os.path.join(d, "lexicon.yaml")
        shutil.copy(ROOT / "lexicon.yaml", p)
        lex = Lexicon(p)
        assert lex.match("别停") is None
        text = Path(p).read_text(encoding="utf-8").replace("[停, 停下,", "[停, 别停, 停下,")
        Path(p).write_text(text, encoding="utf-8")
        os.utime(p, (time.time() + 5, time.time() + 5))
        assert lex.match("别停").intent == "stop"
        Path(p).write_text("intents: {fly: {phrases: {en: [fly]}}}", encoding="utf-8")
        os.utime(p, (time.time() + 10, time.time() + 10))
        assert lex.match("别停").intent == "stop" and lex.last_error
    finally:
        shutil.rmtree(d)


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except AssertionError as e:
                fails += 1
                print("FAIL", name, e)
    sys.exit(1 if fails else 0)

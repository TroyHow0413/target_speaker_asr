"""End-to-end: wheelchair server + /ws/wheelchair/audio + /ws/events + heartbeat, with fake tone backends.

    python tests/test_wheelchair_e2e.py
Starts the server on 127.0.0.1:8029 with a temporary profiles dir / state file (nothing outside a temp dir
is written), streams tones in real time and checks the events, timestamps and heartbeat states.
"""
import asyncio
import json
import os
import shutil
import struct
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np  # noqa: E402
import uvicorn  # noqa: E402
import websockets  # noqa: E402

import fake_backends as fb  # noqa: E402
from tsasr.base import SAMPLE_RATE  # noqa: E402
from tsasr.wheelchair.config import load_wheelchair_config  # noqa: E402
from tsasr.wheelchair.server import create_wheelchair_app  # noqa: E402

PORT = 8029
BASE = f"ws://127.0.0.1:{PORT}"


def make_cfg(tmp: str) -> dict:
    cfg = load_wheelchair_config(str(ROOT / "config_wheelchair.yaml"))
    cfg["plugins"] = ["fake_backends"]
    cfg["use"] = {"vad": "energy", "speaker": "fake_tone", "stt": "fake_tone", "denoiser": "none"}
    cfg["presets"].setdefault("stt", {})["fake_long"] = {"name": "fake_tone_long", "params": {}}
    cfg["profiles_dir"] = os.path.join(tmp, "profiles")
    cfg["state_file"] = os.path.join(tmp, "state.json")
    cfg["history_file"] = os.path.join(tmp, "history.json")
    cfg["server"].update({"preload": False, "idle_unload_s": 0, "token": None})
    cfg["pipeline"].update({"speaker_verify": True, "similarity_threshold": 0.5, "min_silence_ms": 400})
    cfg["enrollment"] = {"min_speech_seconds": 1.0}
    w = cfg["wheelchair"]
    w.update({"event_log": os.path.join(tmp, "events.jsonl"), "kws": [{"name": "fake_tone", "lang": "zh"}],
              "heartbeat_hz": 10,
              "audio_timeout_s": 0.5, "degraded_hold_s": 2.0, "profile": "target", "stt_long": "fake_long"})
    return cfg


def clip(parts):
    """parts: [(freq or None for silence, seconds)] -> audio with low noise everywhere (energy VAD floor)."""
    rng = np.random.default_rng(0)
    out = [fb.tone(f, s) if f else np.zeros(int(s * SAMPLE_RATE), np.float32) for f, s in parts]
    a = np.concatenate([np.zeros(int(0.5 * SAMPLE_RATE), np.float32)] + out)
    return (a + 0.001 * rng.standard_normal(a.size)).astype(np.float32)


async def stream(audio, collected, beats):
    async def listen(stop):
        async with websockets.connect(f"{BASE}/ws/events") as ws:
            while not stop.is_set():
                try:
                    ev = json.loads(await asyncio.wait_for(ws.recv(), 0.2))
                except asyncio.TimeoutError:
                    continue
                if ev["type"] != "hello":
                    (beats if ev["type"] == "heartbeat" else collected).append(ev)

    stop = asyncio.Event()
    lt = asyncio.create_task(listen(stop))
    await asyncio.sleep(0.4)
    pcm = (audio * 32767).astype("<i2").tobytes()
    step = int(0.1 * SAMPLE_RATE) * 2
    async with websockets.connect(f"{BASE}/ws/wheelchair/audio?ts=1") as ws:
        ready = json.loads(await ws.recv())
        assert ready["type"] == "ready", ready
        t0 = time.time()
        for i in range(0, len(pcm), step):
            t_first = t0 + (i // 2) / SAMPLE_RATE
            await asyncio.sleep(max(0.0, t_first + 0.1 - time.time()))
            await ws.send(struct.pack("<d", t_first) + pcm[i:i + step])
        await ws.send(json.dumps({"type": "flush"}))
        await asyncio.sleep(1.0)
    await asyncio.sleep(0.8)  # source closed -> heartbeat goes "down"
    stop.set()
    await lt
    return t0


def main():
    tmp = tempfile.mkdtemp()
    fails = []

    def check(name, cond, detail=""):
        print(("ok   " if cond else "FAIL ") + name + ("" if cond else f"   {detail}"), flush=True)
        if not cond:
            fails.append(name)

    try:
        cfg = make_cfg(tmp)
        app = create_wheelchair_app(cfg)
        app.state.engine.enroll("target", clip([(280, 3.0), (None, 0.5)]))
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=PORT, log_level="warning"))
        th = threading.Thread(target=server.run, daemon=True)
        th.start()
        while not server.started:
            time.sleep(0.05)

        # 0) short command before command enrollment: 0.55 vs the long enrollment < speaker_threshold 0.6
        events, beats = [], []
        asyncio.run(stream(clip([(300, 0.8), (None, 1.0)]), events, beats))
        rej = [e for e in events if e.get("rejected_intent") == "turn_left"]
        check("short 左转 without command enrollment: refused (profile score too low)",
              not any(e["type"] == "voice_command" for e in events) and rej and rej[0]["speaker_ref"] == "profile"
              and abs(rej[0]["speaker_score"] - 0.55) < 0.01, events)

        # enroll the command 3 times over HTTP, like the UI/tablet would
        import io
        import requests
        import soundfile as sf
        for _ in range(3):
            buf = io.BytesIO()
            sf.write(buf, clip([(300, 0.6), (None, 0.5)]), SAMPLE_RATE, format="WAV")
            r = requests.post(f"http://127.0.0.1:{PORT}/wheelchair/commands/target/turn_left",
                              files={"file": ("c.wav", buf.getvalue(), "audio/wav")})
            assert r.status_code == 200, r.text
        listed = requests.get(f"http://127.0.0.1:{PORT}/wheelchair/commands/target").json()
        check("command enrollment stored 3 clips", listed["samples"] == {"turn_left": 3}, listed)
        bad = requests.post(f"http://127.0.0.1:{PORT}/wheelchair/commands/target/fly",
                            files={"file": ("c.wav", buf.getvalue(), "audio/wav")})
        check("unknown intent refused", bad.status_code == 400, bad.text)

        # 1) normal operation --------------------------------------------------------------------
        log_path = Path(cfg["wheelchair"]["event_log"])
        n_logged_before = len(log_path.read_text(encoding="utf-8").splitlines())
        events, beats = [], []
        # target 左转 | target 停 | bystander 左转 | long sentence | turn right | bystander 停 | target 好的 | bystander 好的
        audio = clip([(300, 0.8), (None, 1.0), (320, 0.6), (None, 1.0), (600, 0.8), (None, 1.0),
                      (340, 1.2), (None, 1.0), (360, 0.8), (None, 1.0), (620, 0.6), (None, 1.0),
                      (380, 0.6), (None, 1.0), (640, 0.6), (None, 1.0)])
        t0 = asyncio.run(stream(audio, events, beats))
        print("events:", *[json.dumps(e, ensure_ascii=False) for e in events], sep="\n  ")
        cmds = [e for e in events if e["type"] == "voice_command"]
        utts = [e for e in events if e["type"] == "utterance"]
        check("left turn from target -> command, checked against the enrolled command clips",
              any(c["intent"] == "turn_left" and c["speaker_ref"] == "command" for c in cmds), cmds)
        stops = [c for c in cmds if c["intent"] == "stop"]
        check("stop -> fast-path command without speaker fields",
              any(c["path"] == "fast" and c["speaker_match"] is None for c in stops), stops)
        # target's 停 at 2.3-2.9 s of the clip: the fast path sends it, the STT path must not send it again
        target_stop = [c for c in stops if t0 + 2.3 <= c["t_audio_end"] <= t0 + 3.4]
        check("target's stop sent exactly once (STT path deduplicated)",
              len(target_stop) == 1 and target_stop[0]["path"] == "fast", target_stop)
        check("bystander's stop accepted (no speaker check on stop)",
              any(t0 + 9.7 <= c["t_audio_end"] <= t0 + 10.5 and c["path"] == "fast" for c in stops), stops)
        fast_lat = [c["t_emit"] - c["t_audio_end"] for c in stops if c["path"] == "fast"]
        check("fast stop: detection -> event < 100 ms", fast_lat and all(0 <= x < 0.1 for x in fast_lat), fast_lat)
        check("fast stop fires while the word is still being said (before the pipeline's silence wait)",
              target_stop and target_stop[0]["t_audio_end"] < t0 + 2.9, target_stop)
        check("heartbeat never reports the stop path missing",
              not any("stop_path_missing" in b["reasons"] for b in beats), beats[:1])
        check("turn right (en) -> command", any(c["intent"] == "turn_right" for c in cmds), cmds)
        check("bystander's 左转 -> no command, only a refused utterance",
              sum(c["intent"] == "turn_left" for c in cmds) == 1 and
              any(u.get("rejected_intent") == "turn_left" and u["reason"] == "speaker_mismatch" for u in utts), utts)
        oks = [u for u in utts if u["text"].endswith("好的")]
        check("short talk: target's goes to the LLM, bystander's is dropped",
              len(oks) == 1 and oks[0]["route"] == "llm" and oks[0]["speaker_match"] is True, oks)
        check("not-a-command sentence -> LLM, re-transcribed by the long STT",
              any(u["route"] == "llm" and u["text"] == "[long] 帮我打开窗户" and u["stt"] == "long" for u in utts), utts)
        left = next(c for c in cmds if c["intent"] == "turn_left")
        # the tone starts 0.5 s into the clip; VAD pre-roll may move the start up to ~0.25 s earlier
        exp = t0 + 0.5
        check("t_audio_start is the capture time", abs(left["t_audio_start"] - exp) < 0.35,
              (left["t_audio_start"] - exp))
        lat = [c["t_emit"] - c["t_audio_end"] for c in cmds]
        check("latency end of speech -> event < 800 ms", all(0 <= x < 0.8 for x in lat), lat)
        states = [b["state"] for b in beats]
        check("heartbeat ~10 Hz", len(beats) >= 8 * (beats[-1]["t"] - beats[0]["t"]), len(beats))
        check("heartbeat listening while audio flows", "listening" in states, set(states))
        check("heartbeat down after the source disconnects",
              beats[-1]["state"] == "down" and "no_audio_source" in beats[-1]["reasons"], beats[-1])
        logged = log_path.read_text(encoding="utf-8").splitlines()[n_logged_before:]
        check("event log has every non-heartbeat event", len(logged) == len(events), (len(logged), len(events)))

        # 2) speaker backend broken (§4.3) -------------------------------------------------------
        fb.FAIL_SPEAKER = True
        events, beats = [], []
        asyncio.run(stream(clip([(300, 0.8), (None, 1.0), (320, 0.6), (None, 1.0)]), events, beats))
        fb.FAIL_SPEAKER = False
        print("events:", *[json.dumps(e, ensure_ascii=False) for e in events], sep="\n  ")
        cmds = [e for e in events if e["type"] == "voice_command"]
        check("speaker down: direction word refused", not any(c["intent"] == "turn_left" for c in cmds) and
              any(e.get("rejected_intent") == "turn_left" and e["reason"] == "speaker_unverified" for e in events),
              events)
        check("speaker down: stop still works", any(c["intent"] == "stop" for c in cmds) and
              sum(c["intent"] == "stop" for c in cmds) == 1, cmds)
        check("speaker down: heartbeat degraded", any(b["state"] == "degraded" and "speaker_backend_error"
                                                      in b["reasons"] for b in beats), {b["state"] for b in beats})
        # 3) dialogue path in parallel: a long sentence, then a command right after it ----------------
        events, beats = [], []
        fb.LONG_DELAY_S = 2.5   # still busy with the sentence when the command arrives
        asyncio.run(stream(clip([(400, 2.0), (None, 0.6), (300, 0.8), (None, 2.5), (660, 2.0), (None, 1.5)]),
                           events, beats))
        fb.LONG_DELAY_S = 1.0
        print("events:", *[json.dumps(e, ensure_ascii=False) for e in events], sep="\n  ")
        long_u = [e for e in events if e["type"] == "utterance" and "天气" in e["text"]]
        left = [e for e in events if e.get("intent") == "turn_left"]
        check("long sentence goes straight to the long STT", len(long_u) == 1 and long_u[0]["stt"] == "long"
              and long_u[0]["text"].startswith("[long]") and long_u[0]["speaker_match"] is True, long_u)
        check("command right after a long sentence is not held up by the slow long STT",
              left and left[0]["t_emit"] - left[0]["t_audio_end"] < 0.8 and long_u
              and left[0]["t_emit"] < long_u[0]["t_emit"], (left, long_u))
        check("bystander's long talk is dropped", not any("随便" in e.get("text", "") for e in events), events)

        # 4) long STT broken: falls back to the control STT, heartbeat degraded ------------------------
        fb.FAIL_LONG = True
        events, beats = [], []
        asyncio.run(stream(clip([(400, 2.0), (None, 1.5)]), events, beats))
        fb.FAIL_LONG = False
        fall = [e for e in events if e["type"] == "utterance"]
        check("long STT failure -> control STT transcript", len(fall) == 1 and fall[0]["stt"] == "control"
              and fall[0]["text"] == "今天天气不错我们出去走走", fall)
        check("long STT failure -> heartbeat degraded",
              any("stt_long_error" in b["reasons"] for b in beats), {tuple(b["reasons"]) for b in beats})
        health = requests.get(f"http://127.0.0.1:{PORT}/wheelchair/health").json()
        check("health shows the long STT slot", health["stt_long"]["backend"] == "fake_tone_long", health["stt_long"])

        server.should_exit = True
        th.join(5)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("\nFAILED: " + ", ".join(fails) if fails else "\nall passed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

"""Offline evaluation of the wheelchair voice service against AUDIO_WORKSPACE_SPEC.md §6.

Each clip runs through the same code as the live server (WheelchairSession + stop-word KWS + router), fed in
100 ms chunks but faster than real time. Latency is therefore reconstructed, not measured on a clock:

    latency = (audio position when the event fired - end of speech) + processing time of that chunk

which equals the live latency as long as processing keeps up with real time (check `realtime_factor`).
The ttl rule is not exercised offline (audio time runs ahead of the wall clock).

Speaker thresholds: besides the end-to-end run (with the configured thresholds), every direction-word clip is
also scored directly - profile similarity and command-clip similarity - so FAR/FRR can be swept over thresholds
without re-running anything.
"""
from __future__ import annotations

import logging
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ..audio import load_audio_bytes
from ..base import SAMPLE_RATE
from ..config import resolve_path
from ..engine import Engine
from ..pipeline import PipelineParams, extract_speech
from .command import CommandRouter
from .events import Health
from .kws import FastStopMemo, StopDetector, build_kws, fast_stop_event
from .lexicon import INTENTS, Lexicon
from .session import WheelchairSession, speech_end
from .speaker import CommandVoices, ShortCommandGate
from .stt_long import LongStt

log = logging.getLogger("tsasr.wheelchair.evaluate")

DIRECTION = [i for i in INTENTS if i != "stop"]
PROFILE = "evaltarget"
CHUNK = SAMPLE_RATE // 10
PAD_BEFORE, PAD_AFTER = 0.5, 1.5

# §6 targets (phase 1). "max" = value must be <= target, "min" = >= target.
TARGETS = {
    "command_accuracy_static": ("min", 0.95), "command_accuracy_moving": ("min", 0.90),
    "far": ("max", 0.01), "frr": ("max", 0.10), "stop_miss_rate": ("max", 0.01),
    "stop_latency_p95_ms": ("max", 500.0), "direction_latency_p95_ms": ("max", 800.0),
}


class _Capture:
    """Stands in for the EventBus: records each event with the audio position and chunk time when it fired."""

    def __init__(self):
        self.events: List[dict] = []
        self.pos = 0
        self.chunk_t0 = time.perf_counter()

    def publish(self, ev: dict) -> None:
        self.events.append({"event": ev, "pos": self.pos, "proc_s": time.perf_counter() - self.chunk_t0})


class Evaluator:
    def __init__(self, cfg: dict, enroll_audio: np.ndarray, command_dir: Optional[str] = None):
        cfg = dict(cfg)
        self._tmp = tempfile.TemporaryDirectory(prefix="tsasr_eval_")
        cfg["profiles_dir"] = str(Path(self._tmp.name) / "profiles")   # never touches the shared profiles
        cfg["state_file"] = str(Path(self._tmp.name) / "state.json")
        self.cfg, w = cfg, cfg["wheelchair"]
        self.engine = Engine(cfg)
        self.engine.enroll(PROFILE, enroll_audio)
        self.lexicon = Lexicon(resolve_path(w["lexicon"]))
        self.router = CommandRouter(self.lexicon, w["speaker_threshold"], w["ttl_ms"])
        self.voices = CommandVoices(self.engine)
        self.n_command_clips: Dict[str, int] = {}
        if command_dir and Path(command_dir).is_dir():
            for d in sorted(Path(command_dir).iterdir()):
                if d.is_dir() and d.name in INTENTS:
                    for f in sorted(d.iterdir()):
                        if f.is_file():
                            try:
                                self.voices.add(PROFILE, d.name, load_audio_bytes(f.read_bytes()))
                            except ValueError as e:
                                log.warning("command clip %s skipped: %s", f, e)
            self.n_command_clips = self.voices.summary(PROFILE)
        self.gate = ShortCommandGate(self.engine, self.voices, w["speaker_threshold"], w["command_threshold"],
                                     w["short_command_s"])
        self.kws = build_kws(w["kws"], self.lexicon) if w.get("kws") else []
        self.long_stt = LongStt(self.engine, w["stt_long"]) if w.get("stt_long") else None
        self.ttl_ms = int(w["ttl_ms"])

    def close(self) -> None:
        self._tmp.cleanup()

    # ---- one clip ------------------------------------------------------------------------
    @staticmethod
    def _pad(audio: np.ndarray, seconds: float, rng) -> np.ndarray:
        """Background noise at the clip's own quietest level. Exact digital silence would be unrealistic: an
        energy VAD then sets its noise floor near -160 dB and takes the clip's normal background for speech."""
        n = SAMPLE_RATE // 50
        fr = audio[: audio.size // n * n].reshape(-1, n)
        level = float(np.sqrt(np.percentile((fr ** 2).mean(axis=1), 10))) if fr.size else 0.0
        return (max(level, 1e-4) * rng.standard_normal(int(seconds * SAMPLE_RATE))).astype(np.float32)

    def run_clip(self, audio: np.ndarray) -> dict:
        rng = np.random.default_rng(0)
        x = np.concatenate([self._pad(audio, PAD_BEFORE, rng), audio, self._pad(audio, PAD_AFTER, rng)])
        end_pos = int((PAD_BEFORE + speech_end(audio)) * SAMPLE_RATE)
        pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
        cap, health, memo = _Capture(), Health(), FastStopMemo()
        health.source_opened(1)
        sess = WheelchairSession(self.engine, PROFILE, self.router, cap, health, 1, None, memo, self.gate,
                                 self.long_stt)
        det = StopDetector(self.kws) if self.kws else None
        base = time.time()
        t_start = time.perf_counter()
        for i in range(0, x.size, CHUNK):
            cap.pos, cap.chunk_t0 = min(i + CHUNK, x.size), time.perf_counter()
            t_first = base + i / SAMPLE_RATE
            if det is not None:
                for lang, phrase, t_end in det.feed(x[i:i + CHUNK], t_first):
                    memo.add(t_end)
                    ev = fast_stop_event(lang, phrase, t_end, self.ttl_ms)
                    if ev is not None:
                        cap.publish(ev)
            sess.feed_pcm16(pcm[i:i + CHUNK].tobytes(), t_first)
        sess.flush()
        sess.close()
        proc = time.perf_counter() - t_start
        out = []
        for e in cap.events:
            ev = e["event"]
            lat = None
            if ev["type"] == "voice_command":
                lat = round(((e["pos"] - end_pos) / SAMPLE_RATE + e["proc_s"]) * 1000.0)
            out.append({**ev, "latency_ms": lat})
        return {"events": out, "realtime_factor": (x.size / SAMPLE_RATE) / max(proc, 1e-6),
                "faults": health.snapshot()["reasons"]}

    def speaker_scores(self, audio: np.ndarray, intent: str) -> dict:
        """Verification only (no STT): profile and command-clip similarity of the clip's speech."""
        params = PipelineParams(vad_threshold=self.engine.defaults.vad_threshold, min_speech_ms=100,
                                min_silence_ms=300, speech_pad_ms=100, max_utterance_s=10.0)
        speech = extract_speech(audio, self.engine.make_vad(), params)
        if speech.size == 0:
            speech = audio
        emb = self.gate.embed(speech, False)
        prof = self.gate.profile_score(PROFILE, emb)
        ref = self.voices.embeddings(PROFILE, intent) if intent in DIRECTION else None
        cmd = float(np.sort(ref @ emb)[::-1][:2].mean()) if ref is not None and len(ref) else None
        return {"duration_s": round(speech.size / SAMPLE_RATE, 2), "profile_score": round(prof, 4),
                "command_score": None if cmd is None else round(cmd, 4)}


# ---- scoring ---------------------------------------------------------------------------------
def classify(row: dict, res: dict) -> dict:
    evs = res["events"]
    cmds = [e for e in evs if e["type"] == "voice_command"]
    dirs = [e for e in cmds if e["intent"] != "stop"]
    stops = [e for e in cmds if e["intent"] == "stop"]
    rejected = [e for e in evs if e.get("rejected_intent")]
    exp, role = row["intent"], row["role"]
    c = {"commands": [e["intent"] for e in cmds]}
    if exp == "stop":
        c["outcome"] = "stop_hit" if stops else "stop_miss"
        if stops:
            c["latency_ms"] = stops[0]["latency_ms"]
            c["path"] = stops[0]["path"]
    elif exp == "none":
        c["outcome"] = "false_trigger" if cmds else "quiet"
        c["false_stops"], c["false_directions"] = len(stops), len(dirs)
    elif role == "target":
        hit = [e for e in dirs if e["intent"] == exp]
        if hit and len({e["intent"] for e in dirs}) == 1:
            c["outcome"], c["latency_ms"] = "correct", hit[0]["latency_ms"]
        elif dirs:
            c["outcome"] = "wrong_command"
        elif any(e["rejected_intent"] == exp for e in rejected):
            c["outcome"] = "speaker_rejected"
        else:
            c["outcome"] = "not_recognized"
    else:
        c["outcome"] = "false_accept" if dirs else "rejected"
    return c


def _p95(v: List[float]) -> Optional[float]:
    return float(np.percentile(v, 95)) if v else None


def summarize(rows: List[dict]) -> dict:
    """rows: manifest row + 'result' (classify output) + 'clip_s' + optional 'scores'."""
    def frac(num, den):
        return round(num / den, 4) if den else None

    by = defaultdict(list)
    for r in rows:
        by[r["result"]["outcome"]].append(r)
    tdir = [r for r in rows if r["role"] == "target" and r["intent"] in DIRECTION]
    odir = [r for r in rows if r["role"] == "other" and r["intent"] in DIRECTION]
    stops = [r for r in rows if r["intent"] == "stop"]
    neg = [r for r in rows if r["intent"] == "none"]
    neg_hours = sum(r["clip_s"] for r in neg) / 3600.0

    def acc(static: bool):  # "moving" = every condition other than static
        sel = [r for r in tdir if (r["condition"] == "static") == static]
        return frac(sum(r["result"]["outcome"] == "correct" for r in sel), len(sel)), len(sel)

    acc_s, n_s = acc(True)
    acc_m, n_m = acc(False)
    m = {
        "command_accuracy_static": acc_s, "command_accuracy_moving": acc_m,
        "far": frac(sum(r["result"]["outcome"] == "false_accept" for r in odir), len(odir)),
        "frr": frac(sum(r["result"]["outcome"] == "speaker_rejected" for r in tdir), len(tdir)),
        "stop_miss_rate": frac(sum(r["result"]["outcome"] == "stop_miss" for r in stops), len(stops)),
        "stop_latency_p95_ms": _p95([r["result"]["latency_ms"] for r in stops if r["result"].get("latency_ms") is not None]),
        "direction_latency_p95_ms": _p95([r["result"]["latency_ms"] for r in tdir if r["result"]["outcome"] == "correct"]),
        "false_stops_per_hour": round(sum(r["result"]["false_stops"] for r in neg) / neg_hours, 2) if neg_hours else None,
        "false_directions_per_hour": round(sum(r["result"]["false_directions"] for r in neg) / neg_hours, 2) if neg_hours else None,
    }
    counts = {"target_direction": len(tdir), "target_direction_static": n_s, "target_direction_other_conditions": n_m,
              "other_direction": len(odir), "stop": len(stops), "none": len(neg), "none_hours": round(neg_hours, 4)}
    checks = {}
    for k, (kind, target) in TARGETS.items():
        v = m.get(k)
        checks[k] = None if v is None else (v >= target if kind == "min" else v <= target)
    # breakdown by duration (spec §6: FAR/FRR per command length) and by noise level
    split = {}
    for name, short in (("<1s", True), (">=1s", False)):
        def sel(r):
            return (r.get("scores", {}).get("duration_s", 0) < 1.0) == short
        t = [r for r in tdir if sel(r)]
        o = [r for r in odir if sel(r)]
        split[name] = {"frr": frac(sum(r["result"]["outcome"] == "speaker_rejected" for r in t), len(t)),
                       "far": frac(sum(r["result"]["outcome"] == "false_accept" for r in o), len(o)),
                       "n_target": len(t), "n_other": len(o)}
    by_snr = {}
    for snr in sorted({r.get("snr") for r in rows}, key=lambda s: (s is not None, -(s or 0))):
        t = [r for r in tdir if r.get("snr") == snr]
        s = [r for r in stops if r.get("snr") == snr]
        by_snr["clean" if snr is None else f"{snr:g} dB"] = {
            "command_accuracy": frac(sum(r["result"]["outcome"] == "correct" for r in t), len(t)),
            "stop_miss_rate": frac(sum(r["result"]["outcome"] == "stop_miss" for r in s), len(s)),
            "n": len(t) + len(s)}
    return {"metrics": m, "checks": checks, "counts": counts, "by_duration": split, "by_snr": by_snr,
            "outcomes": {k: len(v) for k, v in sorted(by.items())}}


def sweep(rows: List[dict], key: str, lo: float = 0.2, hi: float = 0.9, step: float = 0.05) -> dict:
    """FAR / FRR of the speaker check alone over thresholds, for `key` = profile_score | command_score."""
    t = [r["scores"][key] for r in rows if r["role"] == "target" and r["intent"] in DIRECTION
         and r.get("scores", {}).get(key) is not None]
    o = [r["scores"][key] for r in rows if r["role"] == "other" and r["intent"] in DIRECTION
         and r.get("scores", {}).get(key) is not None]
    if not t or not o:
        return {"n_target": len(t), "n_other": len(o), "table": [], "eer": None}
    table = []
    for thr in np.arange(lo, hi + 1e-9, step):
        far = float(np.mean(np.array(o) >= thr))
        frr = float(np.mean(np.array(t) < thr))
        table.append({"threshold": round(float(thr), 2), "far": round(far, 4), "frr": round(frr, 4)})
    eer = min(table, key=lambda r: abs(r["far"] - r["frr"]))
    ok = [r for r in table if r["far"] <= TARGETS["far"][1]]
    return {"n_target": len(t), "n_other": len(o), "table": table, "eer": eer,
            "lowest_threshold_meeting_far": ok[0] if ok else None}

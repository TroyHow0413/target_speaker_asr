"""One live audio source -> wheelchair events.

Reuses the existing `Pipeline` (VAD segmenter, speaker check, STT) unchanged, and adds:
* wall-clock timestamps: every audio chunk carries the Unix time of its first sample (client capture
  time, or server receive time as a fallback), so `t_audio_start` is real (spec §2);
* §4.3 degradation: a speaker backend failure no longer loses the utterance - it is transcribed without
  the speaker check, so stop still works while direction words are refused (no speaker score);
* routing through the lexicon / `CommandRouter`, publishing to the event bus.
"""
from __future__ import annotations

import logging
import time
from collections import deque
from typing import Optional

import numpy as np

from ..audio import pcm16_to_float
from ..base import SAMPLE_RATE
from .command import CommandRouter
from .events import EventBus, Health
from .kws import FastStopMemo
from .speaker import ShortCommandGate

log = logging.getLogger("tsasr.wheelchair.session")


class StreamClock:
    """Maps a position in the audio stream (seconds since the first sample fed) to Unix time."""

    def __init__(self, keep: int = 2000):
        self._anchors: deque = deque(maxlen=keep)   # (sample offset, unix time of that sample)
        self.samples = 0

    def add(self, n_samples: int, t_first: float) -> None:
        self._anchors.append((self.samples, float(t_first)))
        self.samples += n_samples

    def unix(self, stream_s: float) -> Optional[float]:
        pos = stream_s * SAMPLE_RATE
        best = None
        for off, t in reversed(self._anchors):
            if off <= pos:
                best = (off, t)
                break
        if best is None:
            if not self._anchors:
                return None
            best = self._anchors[0]
        return best[1] + (pos - best[0]) / SAMPLE_RATE


class WheelchairSession:
    def __init__(self, engine, profile: str, router: CommandRouter, bus: EventBus, health: Health,
                 sid: int, language: Optional[str] = None, fast_stops: Optional[FastStopMemo] = None,
                 gate: Optional[ShortCommandGate] = None):
        self.engine, self.router, self.bus, self.health, self.sid = engine, router, bus, health, sid
        self.fast_stops = fast_stops  # stops already sent by the KWS fast path for this source
        self.gate = gate              # speaker check for short utterances (commands), §4.2
        self.profile = profile
        self.pipe = engine.new_session(profile, language)
        self.clock = StreamClock()
        self.context = False          # True while the wheelchair side waits for yes/no (phase 2)
        self.timestamps = "client"    # or "server" when chunks arrive without a capture time
        orig = self.pipe.seg.classifier

        def safe_classifier(audio: np.ndarray):
            try:
                return orig(audio)
            except Exception:
                log.exception("speaker check during continuous speech failed")
                self.health.fault("speaker_backend_error")
                return None

        self.pipe.seg.classifier = safe_classifier

    # ---- input -----------------------------------------------------------------
    def feed_pcm16(self, pcm: bytes, t_first: Optional[float] = None) -> None:
        audio = pcm16_to_float(pcm)
        if not audio.size:
            return
        if t_first is None:  # no capture time: assume the chunk ended when it arrived
            self.timestamps = "server"
            t_first = time.time() - audio.size / SAMPLE_RATE
        self.clock.add(audio.size, t_first)
        self.health.audio(self.sid)
        self._handle(self.pipe.seg.feed(audio))

    def flush(self) -> None:
        self._handle(self.pipe.seg.flush())

    # ---- processing ------------------------------------------------------------
    def _handle(self, events: list) -> None:
        for ev in events:
            if ev[0] == "segment":
                self._utterance(ev[3], ev[1], ev[2])

    def _transcribe(self, audio: np.ndarray, t0: float, t1: float) -> Optional[dict]:
        p = self.pipe.p
        if not p.speaker_verify:
            self.health.fault("speaker_filter_off")  # direction words cannot be accepted
        try:
            return self.pipe.process_utterance(audio, t0, t1)
        except Exception:
            log.exception("utterance processing failed")
            if not p.speaker_verify:
                self.health.fault("stt_error")
                return None
        # speaker check or STT failed: retry without the speaker check to tell which one it was
        p.speaker_verify = False
        try:
            res = self.pipe.process_utterance(audio, t0, t1)
        except Exception:
            log.exception("STT failed")
            self.health.fault("stt_error")
            return None
        finally:
            p.speaker_verify = True
        log.error("speaker check failed - transcribed without it (direction words refused)")
        self.health.fault("speaker_backend_error")
        return res

    def _short(self, audio: np.ndarray, t0: float, t1: float):
        """Short utterance (a command, usually): transcribe without the pipeline's speaker gate, then score
        the speaker against the right reference (enrolled command clips or the profile). -> (res, speaker kw)"""
        p = self.pipe.p
        emb = None
        try:
            emb = self.gate.embed(audio, p.denoise_for_verify)
        except Exception:
            log.exception("speaker check failed - direction words refused")
            self.health.fault("speaker_backend_error")
        p.speaker_verify = False
        try:
            res = self.pipe.process_utterance(audio, t0, t1)
        except Exception:
            log.exception("STT failed")
            self.health.fault("stt_error")
            return None, {}
        finally:
            p.speaker_verify = True
        if res.get("type") != "transcript":
            return None, {}
        m = self.router.lexicon.match(res["text"], context=self.context)
        intent = m.intent if (m is not None and m.speaker_required) else None
        try:
            score, ok, ref = self.gate.decide(self.profile, emb, intent)
        except Exception:
            log.exception("speaker scoring failed - direction words refused")
            self.health.fault("speaker_backend_error")
            score, ok, ref = None, None, "none"
        if m is None and score is not None:
            # ordinary short talk: same rule as the pipeline - other speakers are not passed on at all
            prof = score if ref == "profile" else self.gate.profile_score(self.profile, emb)
            if prof < p.similarity_threshold:
                return None, {}
        return res, {"score": score, "speaker_ok": ok, "speaker_ref": ref}

    def _utterance(self, audio: np.ndarray, t0: float, t1: float) -> None:
        t_start = self.clock.unix(t0)
        p = self.pipe.p
        if self.gate is not None and p.speaker_verify and (t1 - t0) <= self.gate.short_command_s:
            res, spk = self._short(audio, t0, t1)
        else:
            res = self._transcribe(audio, t0, t1)
            spk = {"score": None if res is None else res.get("score")}
        if res is None or res.get("type") != "transcript":
            return  # other speaker / empty / failed: nothing to emit
        out = self.router.route(res["text"], res.get("language"), spk["score"], t_start,
                                context=self.context, t_audio_end=self.clock.unix(t1),
                                speaker_ok=spk.get("speaker_ok"), speaker_ref=spk.get("speaker_ref"))
        if out.decision == "expired":
            self.health.fault("command_expired")
        ev = out.event
        if (ev is not None and ev.get("intent") == "stop" and self.fast_stops is not None
                and self.fast_stops.covers(ev.get("t_audio_start"), ev.get("t_audio_end"))):
            log.info("stop %r already sent by the fast path - not repeated", ev["text"])
            return
        if out.event is not None:
            out.event["stt_ms"] = res.get("stt_ms")
            if self.timestamps == "server":
                out.event["t_source"] = "server_receive"   # latency numbers are not exact
            self.bus.publish(out.event)

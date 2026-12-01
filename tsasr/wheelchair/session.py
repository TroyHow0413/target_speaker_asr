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
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from typing import Optional

import numpy as np

from ..audio import pcm16_to_float
from ..base import SAMPLE_RATE
from .command import CommandRouter
from .events import EventBus, Health
from .kws import FastStopMemo
from .speaker import ShortCommandGate
from .stt_long import LongStt

log = logging.getLogger("tsasr.wheelchair.session")


def speech_end(audio: np.ndarray) -> float:
    """Seconds into `audio` where speech ends: end of the last 20 ms frame within 35 dB of the loudest frame."""
    n = SAMPLE_RATE // 50
    fr = audio[: audio.size // n * n].reshape(-1, n)
    if not fr.size:
        return audio.size / SAMPLE_RATE
    db = 20 * np.log10(np.sqrt((fr ** 2).mean(axis=1)) + 1e-9)
    loud = np.nonzero(db > db.max() - 35)[0]
    return (loud[-1] + 1) * n / SAMPLE_RATE if loud.size else audio.size / SAMPLE_RATE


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
                 gate: Optional[ShortCommandGate] = None, long_stt: Optional[LongStt] = None):
        self.engine, self.router, self.bus, self.health, self.sid = engine, router, bus, health, sid
        self.fast_stops = fast_stops  # stops already sent by the KWS fast path for this source
        self.gate = gate              # speaker check for short utterances (commands), §4.2
        self.profile = profile
        self.long_stt = long_stt      # accurate STT for sentences that go to the LLM (§1 dialogue path)
        # Dialogue transcription runs on its own thread: a slow model must never delay the next command.
        self._dialog = ThreadPoolExecutor(1, thread_name_prefix=f"dialogue-{sid}") if long_stt else None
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

    def close(self) -> None:
        """Finish pending dialogue transcriptions (their events are still published)."""
        if self._dialog is not None:
            self._dialog.shutdown(wait=True)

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
        # t1 is the segment end, which includes the VAD's trailing pad (speech_pad_ms of silence). Latency and
        # the ttl are measured from the end of the speech itself, so find it in the audio.
        t_start, t_end = self.clock.unix(t0), self.clock.unix(t0 + speech_end(audio))
        p = self.pipe.p
        short_s = self.gate.short_command_s if self.gate is not None else 1.5
        if self._dialog is not None and (t1 - t0) > short_s:
            # too long to be a command (stop is covered by the KWS fast path): straight to the dialogue path
            self._dialog.submit(self._dialogue, audio, t_start, t_end, None)
            return
        if self.gate is not None and p.speaker_verify and (t1 - t0) <= self.gate.short_command_s:
            res, spk = self._short(audio, t0, t1)
        else:
            res = self._transcribe(audio, t0, t1)
            spk = {"score": None if res is None else res.get("score")}
        if res is None or res.get("type") != "transcript":
            return  # other speaker / empty / failed: nothing to emit
        out = self.router.route(res["text"], res.get("language"), spk["score"], t_start,
                                context=self.context, t_audio_end=t_end,
                                speaker_ok=spk.get("speaker_ok"), speaker_ref=spk.get("speaker_ref"))
        if out.decision == "expired":
            self.health.fault("command_expired")
        ev = out.event
        if (ev is not None and ev.get("intent") == "stop" and self.fast_stops is not None
                and self.fast_stops.covers(ev.get("t_audio_start"), ev.get("t_audio_end"))):
            log.info("stop %r already sent by the fast path - not repeated", ev["text"])
            return
        if self._dialog is not None and out.decision == "utterance":
            # not a command: the LLM gets the accurate model's transcript instead of the fast one
            self._dialog.submit(self._dialogue, audio, t_start, t_end, (ev["speaker_score"], ev["speaker_match"]))
            return
        if out.event is not None:
            out.event["stt"] = "control"
            out.event["stt_ms"] = res.get("stt_ms")
            if self.timestamps == "server":
                out.event["t_source"] = "server_receive"   # latency numbers are not exact
            self.bus.publish(out.event)

    def _dialogue(self, audio: np.ndarray, t_start: Optional[float], t_end: Optional[float], known) -> None:
        """Runs on the dialogue thread. `known` = (speaker_score, speaker_match) when already checked."""
        try:
            p = self.pipe.p
            if known is None:
                score = match = None
                if p.speaker_verify:
                    try:
                        emb = self.gate.embed(audio, p.denoise_for_verify)
                        score = self.gate.profile_score(self.profile, emb)
                    except Exception:
                        log.exception("speaker check failed (dialogue path)")
                        self.health.fault("speaker_backend_error")
                    if score is not None and score < p.similarity_threshold:
                        return  # another speaker: not passed on (same rule as the pipeline)
                    match = None if score is None else score >= self.router.speaker_threshold
            else:
                score, match = known
            stt_audio = audio
            if p.denoise_for_stt:
                den = self.engine.get("denoiser")
                if den is not None:
                    stt_audio = den.enhance(audio)
            language = self.pipe.language or p.language
            t = time.perf_counter()
            used, model = "long", self.long_stt.model_name
            try:
                res = self.long_stt.transcribe(stt_audio, language)
            except Exception:
                log.exception("long-sentence STT failed - falling back to the control STT")
                self.health.fault("stt_long_error")
                used, model = "control", self.engine.specs["stt"]["name"]
                res = self.engine.get("stt").transcribe(stt_audio, language)
            stt_ms = int((time.perf_counter() - t) * 1000)
            text = (res.text or "").strip()
            if not text:
                return
            ev = self.router.utterance_event(text, res.language, score, match, t_start, t_end)
            ev.update({"stt": used, "stt_model": model, "stt_ms": stt_ms})
            if self.timestamps == "server":
                ev["t_source"] = "server_receive"
            self.bus.publish(ev)
        except Exception:
            log.exception("dialogue path failed")
            self.health.fault("stt_error")

"""Speaker gating for short commands (AUDIO_WORKSPACE_SPEC.md §4.2).

Problem: a command like "左转" is ~0.5 s, below the encoder's reliable length (`min_seconds`, 1 s). The
pipeline then tiles the audio, and a tiled 0.5 s clip scores against the long-speech enrollment centroid
much lower and noisier than normal speech - the target is rejected or the threshold has to be lowered.

What this module does:
* Command enrollment: the user records each control word a few times. Those clips are embedded exactly
  like live commands (same tiling), so a live "左转" is compared with the same words in the same voice.
* Short utterances (<= `short_command_s`) are scored here instead of by the pipeline's single threshold:
    - a direction word with enrolled samples of that intent -> mean of the top-2 similarities to those
      samples, needs `command_threshold`;
    - otherwise -> similarity to the profile centroid, needs `speaker_threshold`.
* NOT done on purpose: lengthening the check window with the user's earlier speech. If the user spoke a
  moment ago and a bystander then says "左转", the joined audio would score as the user - more false
  accepts, the one error the spec treats as unacceptable.

Storage (inside the shared profile folder, ignored by the existing server):
    profiles/<id>/commands/<intent>/<timestamp>.wav
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

from ..base import SAMPLE_RATE
from ..pipeline import PipelineParams, extract_speech
from .lexicon import INTENTS

log = logging.getLogger("tsasr.wheelchair.speaker")


def tile_to(audio: np.ndarray, seconds: float) -> np.ndarray:
    """Same rule as the pipeline's short_policy=tile, so enrollment and live clips are treated alike."""
    need = int(seconds * SAMPLE_RATE)
    if audio.size >= need or audio.size == 0:
        return audio
    return np.tile(audio, int(np.ceil(need / audio.size)))[:need]


class CommandVoices:
    """Per-profile, per-intent enrollment clips of the control words, with cached embeddings."""

    MIN_SPEECH_S = 0.2
    MAX_CLIP_S = 4.0

    def __init__(self, engine):
        self.engine = engine
        self._lock = threading.Lock()
        self._cache: Dict[Tuple[str, str, str], np.ndarray] = {}   # (profile, intent, encoder tag) -> [n, d]

    def _dir(self, pid: str, intent: Optional[str] = None) -> Path:
        d = self.engine.store._dir(pid) / "commands"   # _dir validates the profile id
        if intent is not None:
            if intent not in INTENTS:
                raise ValueError(f"unknown intent {intent!r}")
            d = d / intent
        return d

    def add(self, pid: str, intent: str, audio: np.ndarray) -> dict:
        if not self.engine.store.exists(pid):
            raise KeyError(f"profile {pid!r} not found - enroll the voice first")
        params = PipelineParams(vad_threshold=self.engine.defaults.vad_threshold, min_speech_ms=100,
                                min_silence_ms=300, speech_pad_ms=100, max_utterance_s=10.0)
        speech = extract_speech(audio, self.engine.make_vad(), params)
        secs = speech.size / SAMPLE_RATE
        if secs < self.MIN_SPEECH_S:
            raise ValueError(f"only {secs:.2f}s of speech found - say the command clearly once per clip")
        if secs > self.MAX_CLIP_S:
            raise ValueError(f"{secs:.1f}s of speech - record one short command per clip, not a sentence")
        d = self._dir(pid, intent)
        d.mkdir(parents=True, exist_ok=True)
        name = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}.wav"
        sf.write(str(d / name), speech, SAMPLE_RATE, subtype="PCM_16")
        self._forget(pid, intent)
        return {"profile": pid, "intent": intent, "speech_seconds": round(secs, 2),
                "samples": len(list(d.glob("*.wav")))}

    def delete(self, pid: str, intent: Optional[str] = None) -> int:
        d = self._dir(pid, intent)
        files = list(d.rglob("*.wav")) if d.is_dir() else []
        for f in files:
            f.unlink()
        self._forget(pid, intent)
        return len(files)

    def summary(self, pid: str) -> Dict[str, int]:
        d = self._dir(pid)
        if not d.is_dir():
            return {}
        return {sub.name: len(list(sub.glob("*.wav"))) for sub in sorted(d.iterdir())
                if sub.is_dir() and any(sub.glob("*.wav"))}

    def _forget(self, pid: str, intent: Optional[str]) -> None:
        with self._lock:
            for k in [k for k in self._cache if k[0] == pid and (intent is None or k[1] == intent)]:
                del self._cache[k]

    def embeddings(self, pid: str, intent: str) -> Optional[np.ndarray]:
        """[n, d] embeddings of the enrolled clips for this intent (None if there are none)."""
        spk = self.engine.get("speaker")
        key = (pid, intent, spk.tag)
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        d = self._dir(pid, intent)
        files = sorted(d.glob("*.wav")) if d.is_dir() else []
        embs = None
        if files:
            clips = [sf.read(str(f), dtype="float32")[0] for f in files]
            embs = np.stack([spk.embed(tile_to(c, spk.min_seconds)) for c in clips])
        with self._lock:
            self._cache[key] = embs
        return embs


class ShortCommandGate:
    def __init__(self, engine, voices: CommandVoices, speaker_threshold: float, command_threshold: float,
                 short_command_s: float):
        self.engine, self.voices = engine, voices
        self.speaker_threshold = float(speaker_threshold)
        self.command_threshold = float(command_threshold)
        self.short_command_s = float(short_command_s)

    def embed(self, audio: np.ndarray, denoise: bool) -> np.ndarray:
        if denoise:
            den = self.engine.get("denoiser")
            if den is not None:
                audio = den.enhance(audio)
        spk = self.engine.get("speaker")
        return spk.embed(tile_to(audio, spk.min_seconds))

    def profile_score(self, pid: str, emb: np.ndarray) -> float:
        return float(np.dot(emb, self.engine.profile_embedding(pid)))

    def decide(self, pid: str, emb: Optional[np.ndarray], intent: Optional[str]) -> Tuple[Optional[float], Optional[bool], str]:
        """-> (score, speaker_ok, reference). score None = could not verify (speaker_ok None)."""
        if emb is None:
            return None, None, "none"
        if intent is not None:
            ref = self.voices.embeddings(pid, intent)
            if ref is not None and len(ref):
                sims = np.sort(ref @ emb)[::-1]
                s = float(sims[:2].mean())
                return s, s >= self.command_threshold, "command"
        s = self.profile_score(pid, emb)
        return s, s >= self.speaker_threshold, "profile"

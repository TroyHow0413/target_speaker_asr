"""Turns one transcribed utterance into a wheelchair event (AUDIO_WORKSPACE_SPEC.md §2, §4.2, §4.3).

The router never decides about motion: it only labels speech. Decision table for the control path:

    lexicon match?  speaker needed?  speaker ok?   ->  event
    no              -                -                 utterance (route "llm")
    yes (stop)      no               -                 voice_command, speaker fields null
    yes             yes              yes               voice_command
    yes             yes              no / unknown      utterance (route "none", rejected_intent) - never a command
    any command older than ttl_ms (since the end of speech)   nothing (logged)

"unknown" = no speaker score (filter switched off, speaker backend failed): direction words are refused.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional

from .lexicon import Lexicon

log = logging.getLogger("tsasr.wheelchair.command")


@dataclass
class RouteResult:
    event: Optional[dict]   # None = nothing is emitted
    decision: str           # command | utterance | rejected_speaker | expired | empty


def _r(x: Optional[float], n: int = 3) -> Optional[float]:
    return None if x is None else round(float(x), n)


class CommandRouter:
    def __init__(self, lexicon: Lexicon, speaker_threshold: float, ttl_ms: int = 1000):
        self.lexicon = lexicon
        self.speaker_threshold = float(speaker_threshold)
        self.ttl_ms = int(ttl_ms)

    @staticmethod
    def utterance_event(text: str, lang: Optional[str], speaker_score: Optional[float],
                        speaker_match: Optional[bool], t_audio_start: Optional[float],
                        t_audio_end: Optional[float]) -> dict:
        """Dialogue path: a sentence for the LLM. Never a command - commands only come from the control path."""
        return {"type": "utterance", "text": text, "lang": lang, "speaker_match": speaker_match,
                "speaker_score": _r(speaker_score), "route": "llm",
                "t_audio_start": _r(t_audio_start, 3), "t_audio_end": _r(t_audio_end, 3),
                "t_emit": _r(time.time(), 3)}

    def route(self, text: str, lang: Optional[str], speaker_score: Optional[float], t_audio_start: float,
              t_emit: Optional[float] = None, asr_conf: Optional[float] = None,
              context: bool = False, t_audio_end: Optional[float] = None,
              speaker_ok: Optional[bool] = None, speaker_ref: Optional[str] = None) -> RouteResult:
        """Times are Unix seconds. `speaker_score` None = not verified.

        A command's age (for `ttl_ms`) counts from the END of the utterance - the moment the user finished
        saying it - so the speaking time and the end-of-speech silence wait do not use up the ttl."""
        text = (text or "").strip()
        if not text:
            return RouteResult(None, "empty")
        t_emit = time.time() if t_emit is None else t_emit
        times = {"t_audio_start": _r(t_audio_start, 3)}
        if t_audio_end is not None:
            times["t_audio_end"] = _r(t_audio_end, 3)
        times["t_emit"] = _r(t_emit, 3)
        if speaker_ok is None:  # callers with their own decision (short-command gate) pass it in
            speaker_ok = speaker_score is not None and speaker_score >= self.speaker_threshold
        if speaker_ref is not None and speaker_score is not None:
            times["speaker_ref"] = speaker_ref   # "command" (enrolled command clips) or "profile"
        m = self.lexicon.match(text, context=context)

        if m is None:
            return RouteResult({
                "type": "utterance", "text": text, "lang": lang,
                "speaker_match": None if speaker_score is None else speaker_ok,
                "speaker_score": _r(speaker_score), "route": "llm",
                **times,
            }, "utterance")

        if m.speaker_required and not speaker_ok:
            log.info("refused %s (%r): speaker score %s < %.2f", m.intent, text, speaker_score, self.speaker_threshold)
            return RouteResult({
                "type": "utterance", "text": text, "lang": lang, "speaker_match": False,
                "speaker_score": _r(speaker_score), "route": "none",
                "rejected_intent": m.intent, "rule": m.rule,
                "reason": "speaker_unverified" if speaker_score is None else "speaker_mismatch",
                **times,
            }, "rejected_speaker")

        age_ms = (t_emit - (t_audio_end if t_audio_end is not None else t_audio_start)) * 1000.0
        if age_ms > self.ttl_ms:
            log.warning("dropped expired %s (%r): %.0f ms old > ttl %d ms", m.intent, text, age_ms, self.ttl_ms)
            return RouteResult(None, "expired")

        exempt = not m.speaker_required
        return RouteResult({
            "type": "voice_command", "intent": m.intent, "text": text, "lang": lang or m.lang,
            "rule": m.rule, "match_score": m.score,
            "speaker_match": None if exempt else True,
            "speaker_score": None if exempt else _r(speaker_score),
            "asr_conf": _r(asr_conf),
            "path": "normal",     # "fast" is used by the streaming KWS stop path (step 4)
            **times,
            "ttl_ms": self.ttl_ms,
        }, "command")

"""Streaming stop-word detection - the fast path (AUDIO_WORKSPACE_SPEC.md §4.1).

Runs on its own thread per audio source, in parallel with the VAD/speaker/STT pipeline, so a slow STT
call never delays a stop. No speaker check (anyone may stop the wheelchair, by design).

Config (`wheelchair.kws`, a list - one entry per model/language):

    kws:
      - name: sherpa_onnx          # streaming zipformer keyword spotter, CPU
        lang: zh
        tokens: models/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01/tokens.txt
        encoder: .../encoder-epoch-12-avg-2-chunk-16-left-64.onnx
        decoder: .../decoder-epoch-12-avg-2-chunk-16-left-64.onnx
        joiner:  .../joiner-epoch-12-avg-2-chunk-16-left-64.onnx
        tokens_type: ppinyin       # zh models: ppinyin; en (gigaspeech) models: bpe + bpe_model
        # keywords_file: ...       # optional pre-tokenised keywords; default = built from lexicon.yaml stop phrases

Keywords come from the lexicon's `stop` phrases for that language (read at start-up: restart the server
after changing the stop phrases).
"""
from __future__ import annotations

import logging
import os
import tempfile
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from ..base import SAMPLE_RATE
from ..config import resolve_path

log = logging.getLogger("tsasr.wheelchair.kws")

PIECE = 320  # 20 ms: detection position resolution

KWS_BACKENDS: Dict[str, Callable] = {}


def register_kws(name: str):
    def deco(cls):
        KWS_BACKENDS[name] = cls
        return cls
    return deco


class KwsStream:
    """Per-source decoder state. `accept` gets <= PIECE samples and returns the labels detected."""

    def accept(self, audio: np.ndarray) -> List[str]:
        raise NotImplementedError


class KwsBackend:
    lang = "zh"

    def new_stream(self) -> KwsStream:
        raise NotImplementedError


# ---- sherpa-onnx ------------------------------------------------------------------------------
@register_kws("sherpa_onnx")
class SherpaKws(KwsBackend):
    _PATHS = ("tokens", "encoder", "decoder", "joiner", "keywords_file", "bpe_model")

    def __init__(self, lang: str, phrases: List[str], tokens: str, encoder: str, decoder: str, joiner: str,
                 tokens_type: str = "ppinyin", bpe_model: Optional[str] = None, keywords_file: Optional[str] = None,
                 keywords: Optional[List[str]] = None,
                 keywords_score: float = 1.0, keywords_threshold: float = 0.25, max_active_paths: int = 4,
                 num_threads: int = 1, provider: str = "cpu"):
        import sherpa_onnx

        self.lang = lang
        if keywords:  # pre-tokenised lines, e.g. "t íng x ià @停下" - no pypinyin needed
            keywords_file = self._write_lines(keywords)
        elif not keywords_file:  # tokenise the lexicon's stop phrases (sherpa_onnx.text2token needs pypinyin)
            keywords_file = self._write_keywords(sherpa_onnx, phrases, tokens, tokens_type, bpe_model)
        self.spotter = sherpa_onnx.KeywordSpotter(
            tokens=tokens, encoder=encoder, decoder=decoder, joiner=joiner, num_threads=num_threads,
            keywords_file=keywords_file, keywords_score=keywords_score, keywords_threshold=keywords_threshold,
            max_active_paths=max_active_paths, provider=provider)
        self._lock = threading.Lock()  # one spotter shared by all sources' streams

    @staticmethod
    def _write_keywords(sherpa_onnx, phrases, tokens, tokens_type, bpe_model) -> str:
        """Tokenise the lexicon's stop phrases for this model. Each line: `<tokens> @<phrase>`."""
        if not phrases:
            raise ValueError("no stop phrases for this language in the lexicon")
        kw = {"tokens": tokens, "tokens_type": tokens_type}
        if bpe_model:
            kw["bpe_model"] = bpe_model
        encoded = sherpa_onnx.text2token([p.upper() if tokens_type == "bpe" else p for p in phrases], **kw)
        return SherpaKws._write_lines([" ".join(toks) + f" @{phrase}" for phrase, toks in zip(phrases, encoded)])

    @staticmethod
    def _write_lines(lines: List[str]) -> str:
        fd, path = tempfile.mkstemp(prefix="tsasr_kws_", suffix=".txt")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write("".join(line.strip() + "\n" for line in lines))
        log.info("KWS keywords: %s", " | ".join(line.strip() for line in lines))
        return path

    def new_stream(self) -> KwsStream:
        return _SherpaStream(self)


class _SherpaStream(KwsStream):
    def __init__(self, owner: SherpaKws):
        self.o = owner
        self.s = owner.spotter.create_stream()

    def accept(self, audio: np.ndarray) -> List[str]:
        sp, out = self.o.spotter, []
        with self.o._lock:
            self.s.accept_waveform(SAMPLE_RATE, audio)
            while sp.is_ready(self.s):
                sp.decode_stream(self.s)
                r = sp.get_result(self.s)
                if r:
                    out.append(str(r).strip().lstrip("@"))
                    sp.reset_stream(self.s)  # required after a detection
        return out


# ---- building / running ----------------------------------------------------------------------
def build_kws(entries, lexicon) -> List[KwsBackend]:
    """`entries` = wheelchair.kws from the config. Raises when a model cannot be loaded."""
    out: List[KwsBackend] = []
    for e in entries or []:
        e = dict(e)
        name = e.pop("name", "sherpa_onnx")
        if name not in KWS_BACKENDS:
            raise KeyError(f"unknown kws backend {name!r} (available: {sorted(KWS_BACKENDS)})")
        lang = e.pop("lang", "zh")
        for k in SherpaKws._PATHS:
            if e.get(k):
                e[k] = resolve_path(e[k])
        phrases = [p.text for p in lexicon.phrases("stop") if p.lang == lang and not p.contextual]
        out.append(KWS_BACKENDS[name](lang=lang, phrases=phrases, **e))
        log.info("stop-word KWS ready: %s (%s), keywords: %s", name, lang, ", ".join(phrases))
    return out


class FastStopMemo:
    """Remembers fast-path stops of one source, so the slower STT path does not send the same stop again."""

    def __init__(self):
        self._lock = threading.Lock()
        self._times: List[float] = []   # t_audio_end of each fast stop (Unix seconds)

    def add(self, t: float) -> None:
        with self._lock:
            self._times = [x for x in self._times if t - x < 30.0] + [t]

    def covers(self, t_start: Optional[float], t_end: Optional[float], margin: float = 1.0) -> bool:
        if t_end is None:
            return False
        lo = (t_start if t_start is not None else t_end) - margin
        with self._lock:
            return any(lo <= x <= t_end + margin for x in self._times)


class StopDetector:
    """All configured KWS models for one audio source. Call `feed` from the source's KWS thread."""

    def __init__(self, backends: List[KwsBackend], debounce_s: float = 0.5):
        self.streams: List[Tuple[KwsBackend, KwsStream]] = [(b, b.new_stream()) for b in backends]
        self.debounce_s = debounce_s
        self._last_hit: Optional[float] = None

    def feed(self, audio: np.ndarray, t_first: float) -> List[Tuple[str, str, float]]:
        """-> [(lang, phrase, t_audio_end)] where t_audio_end is the Unix time of the audio position at which
        the keyword was detected (20 ms resolution)."""
        hits = []
        for i in range(0, audio.size, PIECE):
            piece = audio[i:i + PIECE]
            t_end = t_first + (i + piece.size) / SAMPLE_RATE
            for b, s in self.streams:
                for phrase in s.accept(piece):
                    if self._last_hit is not None and t_end - self._last_hit < self.debounce_s:
                        continue  # "停停停" or two models hearing the same word: one event
                    self._last_hit = t_end
                    hits.append((b.lang, phrase, t_end))
        return hits


def fast_stop_event(lang: str, phrase: str, t_audio_end: float, ttl_ms: int) -> Optional[dict]:
    t_emit = time.time()
    if (t_emit - t_audio_end) * 1000.0 > ttl_ms:
        log.warning("dropped expired fast stop (%s): %.0f ms old", phrase, (t_emit - t_audio_end) * 1000.0)
        return None
    return {
        "type": "voice_command", "intent": "stop", "text": phrase, "lang": lang,
        "rule": f"stop.kws.{lang}.{phrase}", "match_score": None,
        "speaker_match": None, "speaker_score": None, "asr_conf": None,
        "path": "fast",
        "t_audio_start": None,        # a keyword spotter reports when a word ended, not when it began
        "t_audio_end": round(t_audio_end, 3), "t_emit": round(t_emit, 3),
        "ttl_ms": ttl_ms,
    }

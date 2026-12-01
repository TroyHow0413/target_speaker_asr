"""Control-word lexicon (AUDIO_WORKSPACE_SPEC.md §3): loading, hot reload and whole-utterance matching.

Matching rules
* Whole utterance, never substring: after punctuation and filler words are removed, the utterance must be
  short (``max_zh_chars`` / ``max_en_words``) and must itself be (close to) one lexicon phrase. "go back to
  the room" or "you're right" therefore never trigger a command.
* Fuzzy: similarity = 1 - edit distance / longer length, on characters for English and on pinyin syllables
  for Chinese when ``pypinyin`` is installed (otherwise on characters). Below ``fuzzy_min`` -> no match.
* Every enabled language's phrases are tried regardless of the STT language tag (code-switching: Whisper
  may tag "turn left" inside Chinese speech as zh). Ties between different intents -> no match.
* Safety: only ``stop`` may skip the speaker check; a lexicon that says otherwise is rejected.
"""
from __future__ import annotations

import logging
import os
import re
import threading
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import yaml

log = logging.getLogger("tsasr.wheelchair.lexicon")

INTENTS = ("stop", "turn_left", "turn_right", "forward", "backward", "confirm", "cancel")
SPEAKER_EXEMPT = {"stop"}

try:  # optional: better fuzzy matching for Chinese homophones (向左 vs 像左)
    from pypinyin import lazy_pinyin as _lazy_pinyin
except Exception:  # pragma: no cover - depends on the environment
    _lazy_pinyin = None

_CJK = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
_TAGS = re.compile(r"<\|[^|]*\|>")          # SenseVoice tags such as <|zh|><|NEUTRAL|>
_TOKEN = re.compile(r"[㐀-䶿一-鿿豈-﫿]|[a-z0-9']+")


@dataclass(frozen=True)
class Phrase:
    intent: str
    lang: str
    text: str           # as written in lexicon.yaml
    form: Tuple[str, ...]   # tokens used for comparison
    speaker: bool
    path: str
    contextual: bool

    @property
    def rule(self) -> str:
        return f"{self.intent}.{self.lang}.{self.text}"


@dataclass(frozen=True)
class Match:
    intent: str
    rule: str
    phrase: str
    lang: str
    score: float        # 1.0 = exact
    speaker_required: bool
    path: str
    normalized: str     # the utterance after normalisation (for logs)


@dataclass(frozen=True)
class _Snapshot:
    phrases: Tuple[Phrase, ...]
    languages: Tuple[str, ...]
    max_zh_chars: int
    max_en_words: int
    fuzzy_min: float
    fillers_zh: Tuple[str, ...]
    fillers_en: frozenset


# ---- text helpers -----------------------------------------------------------
def _tokens(text: str) -> List[str]:
    """Lower-case, strip tags/punctuation; one token per Chinese character, one per latin word."""
    text = unicodedata.normalize("NFKC", _TAGS.sub(" ", text or "")).lower()
    return _TOKEN.findall(text)


def _strip_fillers(tokens: List[str], snap: _Snapshot) -> List[str]:
    words = [t for t in tokens if not (not _CJK.match(t) and t in snap.fillers_en)]
    # Chinese fillers can be multi-character ("一下"): remove them from each run of Chinese characters
    out: List[str] = []
    run: List[str] = []

    def flush():
        s = "".join(run)
        for f in snap.fillers_zh:  # longest first (sorted at load time)
            s = s.replace(f, "")
        out.extend(s)
        run.clear()

    for t in words:
        if _CJK.match(t):
            run.append(t)
        else:
            flush()
            out.append(t)
    flush()
    return out


def _compare_form(tokens: List[str]) -> Tuple[str, ...]:
    """Chinese characters -> pinyin syllables (when available) so homophones compare equal."""
    if _lazy_pinyin is None:
        return tuple(tokens)
    return tuple(_lazy_pinyin(t)[0] if _CJK.match(t) else t for t in tokens)


def _levenshtein(a, b) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def _collapse_repeats(tokens: List[str]) -> List[str]:
    """"停停停" / "stop stop" -> one phrase. Whole-phrase repeats ("停下停下") are collapsed too."""
    out = [t for i, t in enumerate(tokens) if i == 0 or t != tokens[i - 1]]
    n = len(out)
    for size in range(1, n // 2 + 1):
        if n % size == 0 and out == out[:size] * (n // size):
            return out[:size]
    return out


# ---- lexicon ------------------------------------------------------------------
class LexiconError(ValueError):
    pass


def _parse(data: dict) -> _Snapshot:
    if not isinstance(data, dict) or not isinstance(data.get("intents"), dict):
        raise LexiconError("lexicon needs an `intents:` mapping")
    m = data.get("match") or {}
    languages = tuple(m.get("languages") or ("zh", "en"))
    phrases: List[Phrase] = []
    for intent, spec in data["intents"].items():
        if intent not in INTENTS:
            raise LexiconError(f"unknown intent {intent!r} (allowed: {', '.join(INTENTS)})")
        spec = spec or {}
        speaker = bool(spec.get("speaker", True))
        if not speaker and intent not in SPEAKER_EXEMPT:
            raise LexiconError(f"intent {intent!r} may not skip the speaker check (only stop may)")
        path = spec.get("path", "normal")
        if path not in ("fast", "normal"):
            raise LexiconError(f"intent {intent!r}: path must be fast or normal")
        for key, contextual in (("phrases", False), ("contextual_phrases", True)):
            for lang, items in (spec.get(key) or {}).items():
                for text in items or []:
                    if not isinstance(text, str):  # unquoted yes/no/on/off become booleans in YAML
                        raise LexiconError(f"intent {intent!r}: phrase {text!r} is not text - put it in quotes")
                    toks = _tokens(text)
                    if not toks:
                        raise LexiconError(f"intent {intent!r}: empty phrase {text!r}")
                    phrases.append(Phrase(intent, str(lang), str(text), _compare_form(toks), speaker, path,
                                          contextual))
    return _Snapshot(
        phrases=tuple(phrases),
        languages=languages,
        max_zh_chars=int(m.get("max_zh_chars", 4)),
        max_en_words=int(m.get("max_en_words", 3)),
        fuzzy_min=float(m.get("fuzzy_min", 0.8)),
        fillers_zh=tuple(sorted((str(f) for f in m.get("fillers_zh") or []), key=len, reverse=True)),
        fillers_en=frozenset(str(f).lower() for f in m.get("fillers_en") or []),
    )


class Lexicon:
    """Thread-safe; re-reads the file when its modification time changes. A file that fails to parse is
    logged and ignored - the last good lexicon stays active (a typo must not disable the stop word)."""

    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        self._mtime: Optional[float] = None
        self.last_error: Optional[str] = None
        self._snap = self._read()  # the first load must succeed
        self._mtime = os.path.getmtime(path)

    def _read(self) -> _Snapshot:
        with open(self.path, encoding="utf-8") as f:
            return _parse(yaml.safe_load(f))

    def maybe_reload(self) -> bool:
        try:
            mtime = os.path.getmtime(self.path)
        except OSError as e:
            self.last_error = f"cannot stat lexicon: {e}"
            return False
        if mtime == self._mtime:
            return False
        with self._lock:
            if mtime == self._mtime:
                return False
            self._mtime = mtime
            try:
                snap = self._read()
            except Exception as e:  # keep the previous lexicon
                self.last_error = f"{type(e).__name__}: {e}"
                log.error("lexicon %s not reloaded, keeping the previous one: %s", self.path, self.last_error)
                return False
            self._snap, self.last_error = snap, None
            log.info("lexicon reloaded: %d phrases", len(snap.phrases))
            return True

    # ---- queries -------------------------------------------------------------
    def phrases(self, intent: Optional[str] = None, enabled_only: bool = True) -> List[Phrase]:
        snap = self._snap
        return [p for p in snap.phrases if (intent is None or p.intent == intent)
                and (not enabled_only or p.lang in snap.languages)]

    def summary(self) -> Dict[str, object]:
        snap = self._snap
        out: Dict[str, object] = {"path": self.path, "languages": list(snap.languages),
                                  "max_zh_chars": snap.max_zh_chars, "max_en_words": snap.max_en_words,
                                  "fuzzy_min": snap.fuzzy_min, "fuzzy_pinyin": _lazy_pinyin is not None,
                                  "last_error": self.last_error, "intents": {}}
        for p in snap.phrases:
            d = out["intents"].setdefault(p.intent, {"speaker": p.speaker, "path": p.path, "phrases": {}})
            d["phrases"].setdefault(p.lang, []).append(p.text + (" (contextual)" if p.contextual else "")
                                                       + ("" if p.lang in snap.languages else " (disabled)"))
        return out

    def match(self, text: str, context: bool = False) -> Optional[Match]:
        """`context=True` while the wheelchair side waits for a yes/no answer (enables contextual phrases)."""
        self.maybe_reload()
        snap = self._snap
        toks = _collapse_repeats(_strip_fillers(_tokens(text), snap))
        if not toks:
            return None
        n_zh = sum(1 for t in toks if _CJK.match(t))
        if n_zh > snap.max_zh_chars or len(toks) - n_zh > snap.max_en_words:
            return None  # too long: normal speech, not a command
        form = _compare_form(toks)
        normalized = " ".join(toks)

        best: Optional[Tuple[float, Phrase]] = None
        tie = False
        for p in snap.phrases:
            if p.lang not in snap.languages or (p.contextual and not context):
                continue
            s = _score(form, p.form, toks)
            if best is None or s > best[0] + 1e-9:
                best, tie = (s, p), False
            elif abs(s - best[0]) <= 1e-9 and p.intent != best[1].intent:
                tie = True
        if best is None or best[0] < snap.fuzzy_min or tie:
            return None
        s, p = best
        return Match(p.intent, p.rule, p.text, p.lang, round(s, 3), p.speaker, p.path, normalized)


def _score(form: Tuple[str, ...], phrase_form: Tuple[str, ...], raw_tokens: List[str]) -> float:
    if form == phrase_form:
        return 1.0
    zh = any(_CJK.match(t) for t in raw_tokens)
    if zh:
        # per syllable (pinyin) or per character; mixing in latin words keeps them as single tokens
        n = max(len(form), len(phrase_form))
        return 1.0 - _levenshtein(form, phrase_form) / n
    sa, sb = " ".join(form), " ".join(phrase_form)
    return 1.0 - _levenshtein(sa, sb) / max(len(sa), len(sb))

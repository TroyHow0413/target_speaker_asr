"""Second STT slot for the dialogue path (AUDIO_WORKSPACE_SPEC.md §1, §5).

The engine keeps exactly one active STT (`use.stt`), shared with the existing servers. The wheelchair needs
two: a fast one for commands (that shared one, e.g. SenseVoice) and an accurate multilingual one for
sentences that go to the LLM (e.g. Whisper large-v3, which also covers Malay). This slot holds the second
model without touching the engine: it is loaded on first use from a preset in config.yaml and unloaded after
`idle_unload_s` without use.
"""
from __future__ import annotations

import gc
import logging
import threading
import time
from typing import Optional

import numpy as np

from .. import registry
from ..base import Transcript
from ..device import describe_device

log = logging.getLogger("tsasr.wheelchair.stt_long")


class LongStt:
    def __init__(self, engine, preset: str):
        self.spec = engine._resolve("stt", preset=preset)   # raises for an unknown preset / backend
        self.preset = preset
        self._lock = threading.Lock()
        self._inst = None
        self._busy = 0
        self._last_used = time.monotonic()

    @property
    def model_name(self) -> str:
        p = self.spec["params"]
        m = str(p.get("model_size_or_path") or p.get("model") or self.spec["name"])
        return m.replace("\\", "/").rstrip("/").split("/")[-1]

    def _get(self):
        with self._lock:
            if self._inst is None:
                t0 = time.perf_counter()
                log.info("loading long-sentence STT: %s %s ...", self.spec["name"], self.spec["params"])
                self._inst = registry.create("stt", self.spec["name"], self.spec["params"])
                log.info("loaded long-sentence STT in %.1fs on %s", time.perf_counter() - t0,
                         describe_device(getattr(self._inst, "device", "cpu")))
            self._busy += 1
            return self._inst

    def transcribe(self, audio: np.ndarray, language: Optional[str] = None) -> Transcript:
        inst = self._get()
        try:
            return inst.transcribe(audio, language)
        finally:
            with self._lock:
                self._busy -= 1
                self._last_used = time.monotonic()

    def unload_if_idle(self, idle_s: float) -> bool:
        with self._lock:
            if self._inst is None or self._busy or time.monotonic() - self._last_used < idle_s:
                return False
            inst, self._inst = self._inst, None
        try:
            inst.close()
        except Exception:
            log.exception("error while closing the long-sentence STT")
        del inst
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        log.info("long-sentence STT unloaded (idle)")
        return True

    def describe(self) -> dict:
        return {"preset": self.preset, "backend": self.spec["name"], "model": self.model_name,
                "loaded": self._inst is not None}

"""Event bus (`/ws/events` subscribers) and the health state behind the heartbeat (spec §2, §4.3)."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from typing import Dict, List, Optional, Set

log = logging.getLogger("tsasr.wheelchair.events")


class EventBus:
    """Broadcast JSON events to every subscriber. `publish()` may be called from any thread.

    A slow subscriber never blocks the others or the audio thread: its queue is bounded and the oldest
    events are dropped (heartbeats keep flowing, so its watchdog still sees the service alive)."""

    def __init__(self, queue_size: int = 256, log_path: Optional[str] = None):
        self._subs: Set[asyncio.Queue] = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._queue_size = queue_size
        self._log_lock = threading.Lock()
        self._log_file = None
        if log_path:
            os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
            self._log_file = open(log_path, "a", encoding="utf-8")

    def bind(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=self._queue_size)
        self._subs.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subs.discard(q)

    @property
    def subscribers(self) -> int:
        return len(self._subs)

    def publish(self, event: dict) -> None:
        if self._log_file is not None and event.get("type") != "heartbeat":
            with self._log_lock:
                self._log_file.write(json.dumps(event, ensure_ascii=False) + "\n")
                self._log_file.flush()
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            self._fanout(event)
        else:
            loop.call_soon_threadsafe(self._fanout, event)

    def _fanout(self, event: dict) -> None:
        for q in list(self._subs):
            if q.full():
                try:
                    q.get_nowait()  # drop the oldest
                except asyncio.QueueEmpty:
                    pass
            q.put_nowait(event)

    def close(self) -> None:
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None


class Health:
    """Tracks what the heartbeat reports.

    down      no audio source connected, no audio for `audio_timeout_s`, or the stop path is broken
    degraded  a speaker / STT failure (or an expired command) within the last `degraded_hold_s`
    listening otherwise
    """

    def __init__(self, audio_timeout_s: float = 1.0, degraded_hold_s: float = 10.0):
        self.audio_timeout_s = audio_timeout_s
        self.degraded_hold_s = degraded_hold_s
        self._lock = threading.Lock()
        self._sources: Dict[int, float] = {}       # source id -> monotonic time of its last audio chunk
        self._faults: Dict[str, float] = {}        # reason -> monotonic time it last happened
        self._down: Dict[str, str] = {}            # persistent "down" reasons (e.g. stop path missing)

    # ---- audio sources ---------------------------------------------------------
    def source_opened(self, sid: int) -> None:
        with self._lock:
            self._sources[sid] = time.monotonic()

    def source_closed(self, sid: int) -> None:
        with self._lock:
            self._sources.pop(sid, None)

    def audio(self, sid: int) -> None:
        with self._lock:
            self._sources[sid] = time.monotonic()

    # ---- faults ------------------------------------------------------------------
    def fault(self, reason: str) -> None:
        with self._lock:
            if reason not in self._faults or time.monotonic() - self._faults[reason] > self.degraded_hold_s:
                log.warning("degraded: %s", reason)
            self._faults[reason] = time.monotonic()

    def set_down(self, key: str, reason: Optional[str]) -> None:
        with self._lock:
            if reason:
                self._down[key] = reason
            else:
                self._down.pop(key, None)

    def snapshot(self) -> dict:
        now = time.monotonic()
        with self._lock:
            down: List[str] = list(self._down.values())
            if not self._sources:
                down.append("no_audio_source")
            elif all(now - t > self.audio_timeout_s for t in self._sources.values()):
                down.append("no_audio")
            degraded = sorted(r for r, t in self._faults.items() if now - t <= self.degraded_hold_s)
        if down:
            return {"state": "down", "reasons": sorted(set(down)) + degraded}
        if degraded:
            return {"state": "degraded", "reasons": degraded}
        return {"state": "listening", "reasons": []}

    def heartbeat(self) -> dict:
        return {"type": "heartbeat", "t": round(time.time(), 3), **self.snapshot()}

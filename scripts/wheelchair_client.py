"""Test client for the wheelchair server (run_server_wheelchair.py).

    python scripts/wheelchair_client.py listen [--heartbeats]
    python scripts/wheelchair_client.py stream clip.wav --profile alice [--fast] [--no-ts]

`listen` prints every event from /ws/events. `stream` sends an audio file to /ws/wheelchair/audio in real
time (as a microphone would), with the capture time of every chunk, while printing the events it causes and
the latency "end of speech -> event" (t_emit - t_audio_end).
"""
import argparse
import asyncio
import json
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import websockets  # noqa: E402

from tsasr.audio import load_audio_bytes  # noqa: E402
from tsasr.base import SAMPLE_RATE  # noqa: E402


def show(ev: dict, heartbeats: bool) -> None:
    if ev.get("type") == "heartbeat":
        if heartbeats:
            print(f"[heartbeat] {ev['state']} {','.join(ev.get('reasons') or [])}", flush=True)
        return
    line = json.dumps(ev, ensure_ascii=False)
    if ev.get("t_emit") and ev.get("t_audio_end"):
        line += f"   <- {1000 * (ev['t_emit'] - ev['t_audio_end']):.0f} ms after end of speech"
    print(line, flush=True)


async def listen(base: str, token: str, heartbeats: bool, stop: asyncio.Event = None) -> None:
    async with websockets.connect(f"{base}/ws/events{token}") as ws:
        while stop is None or not stop.is_set():
            try:
                msg = await asyncio.wait_for(ws.recv(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            show(json.loads(msg), heartbeats)


async def stream(base: str, token: str, path: str, profile: str, chunk_ms: int, fast: bool, ts: bool,
                 heartbeats: bool, tail_s: float) -> None:
    audio = load_audio_bytes(Path(path).read_bytes())
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
    step = int(SAMPLE_RATE * chunk_ms / 1000) * 2
    stop = asyncio.Event()
    listener = asyncio.create_task(listen(base, token, heartbeats, stop))
    await asyncio.sleep(0.3)
    sep = "&" if token else "?"
    url = f"{base}/ws/wheelchair/audio{token}{sep}profile={profile}&ts={int(ts)}"
    async with websockets.connect(url, max_size=None) as ws:
        print(await ws.recv(), flush=True)
        t_start = time.time()
        for i in range(0, len(pcm), step):
            chunk = pcm[i:i + step]
            t_first = t_start + (i // 2) / SAMPLE_RATE   # capture time of the chunk's first sample
            if not fast:  # a real microphone delivers the chunk only once it has been recorded
                delay = t_first + len(chunk) / 2 / SAMPLE_RATE - time.time()
                if delay > 0:
                    await asyncio.sleep(delay)
            await ws.send((struct.pack("<d", t_first) + chunk) if ts else chunk)
        await ws.send(json.dumps({"type": "flush"}))
        await asyncio.sleep(tail_s)  # let the last utterance finish
    stop.set()
    await listener


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8020")
    ap.add_argument("--token", default=None)
    ap.add_argument("--heartbeats", action="store_true", help="also print heartbeats")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("listen")
    s = sub.add_parser("stream")
    s.add_argument("audio")
    s.add_argument("--profile", required=True)
    s.add_argument("--chunk-ms", type=int, default=100)
    s.add_argument("--fast", action="store_true", help="send as fast as possible (latency numbers meaningless)")
    s.add_argument("--no-ts", action="store_true", help="send raw PCM16 without capture timestamps")
    s.add_argument("--tail", type=float, default=3.0, help="seconds to keep listening after the file ends")
    a = ap.parse_args()
    token = f"?token={a.token}" if a.token else ""
    try:
        if a.cmd == "listen":
            asyncio.run(listen(a.url, token, a.heartbeats))
        else:
            asyncio.run(stream(a.url, token, a.audio, a.profile, a.chunk_ms, a.fast, not a.no_ts, a.heartbeats,
                               a.tail))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

# NOTE: deliberately no `from __future__ import annotations` - FastAPI inspects real annotations.
"""Wheelchair server = the existing web UI / enroll / stream app (same code, same models and settings)
plus the wheelchair routes:

    /ws/events            subscribe: voice_command / utterance / heartbeat, one JSON object per message
    /ws/wheelchair/audio  send audio: binary messages = 8-byte little-endian float64 Unix capture time of the
                          first sample + 16 kHz mono PCM16 (or ?ts=0 for raw PCM16, timed on arrival);
                          text messages: {"type": "flush"} | {"type": "context", "awaiting_confirm": true}
    /wheelchair/health | /wheelchair/lexicon | /wheelchair/match   (debug)
"""
import argparse
import asyncio
import json
import logging
import queue
import struct
import threading
import time
from contextlib import asynccontextmanager
from itertools import count
from typing import Optional

import uvicorn
from fastapi import (Depends, FastAPI, File, Header, HTTPException, Query, UploadFile, WebSocket,
                     WebSocketDisconnect)
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from starlette.routing import Mount

from ..audio import load_audio_bytes, pcm16_to_float
from ..base import SAMPLE_RATE
from ..config import resolve_path
from ..server import _check_port_free, create_app
from .command import CommandRouter
from .config import load_wheelchair_config
from .events import EventBus, Health
from .kws import FastStopMemo, StopDetector, build_kws, fast_stop_event
from .lexicon import Lexicon
from .session import WheelchairSession
from .speaker import CommandVoices, ShortCommandGate
from .stt_long import LongStt

log = logging.getLogger("tsasr.wheelchair")

_FLUSH = object()
_TS = struct.Struct("<d")


class MatchBody(BaseModel):
    text: str
    lang: Optional[str] = None
    speaker_score: Optional[float] = None
    context: bool = False
    age_ms: float = 0.0     # how long ago the audio started (to try the ttl rule)


def _move_static_mount_last(app: FastAPI) -> None:
    """create_app() mounts the web UI at "/" as its last route; that mount swallows every path, so any
    route added afterwards would never be reached. Move the mount back to the end."""
    routes = app.router.routes
    mounts = [r for r in routes if isinstance(r, Mount) and r.path == ""]
    for m in mounts:
        routes.remove(m)
        routes.append(m)


def create_wheelchair_app(cfg: dict) -> FastAPI:
    app = create_app(cfg)
    engine = app.state.engine
    wcfg = cfg["wheelchair"]
    token = (cfg.get("server") or {}).get("token")
    started = time.time()

    def auth(x_token: Optional[str] = Header(None), token_q: Optional[str] = Query(None, alias="token"),
             authorization: Optional[str] = Header(None)):
        bearer = authorization[7:].strip() if authorization and authorization.lower().startswith("bearer ") else None
        if token and token not in (x_token, token_q, bearer):
            raise HTTPException(401, "bad or missing token")

    def ws_token_ok(token_q: Optional[str]) -> bool:
        return not token or token_q == token

    # ---- lexicon / routing -----------------------------------------------------------
    lexicon = Lexicon(resolve_path(wcfg["lexicon"]))
    router = CommandRouter(lexicon, wcfg["speaker_threshold"], wcfg["ttl_ms"])

    # ---- short-command speaker gate (§4.2) --------------------------------------------
    voices = CommandVoices(engine)
    gate = ShortCommandGate(engine, voices, wcfg["speaker_threshold"], wcfg["command_threshold"],
                            wcfg["short_command_s"])

    # ---- second STT for the dialogue path (§1, §5): null = the shared control STT does everything
    long_stt = LongStt(engine, wcfg["stt_long"]) if wcfg.get("stt_long") else None

    # ---- event bus + heartbeat ---------------------------------------------------------
    bus = EventBus(log_path=resolve_path(wcfg["event_log"]) if wcfg.get("event_log") else None)
    health_state = Health(audio_timeout_s=float(wcfg["audio_timeout_s"]),
                          degraded_hold_s=float(wcfg["degraded_hold_s"]))
    # Stop-word fast path (§4.1). Without it the service reports "down": nobody should rely on it then.
    kws_backends = []
    if not wcfg.get("kws"):
        health_state.set_down("kws", "stop_path_missing")
    else:
        try:
            kws_backends = build_kws(wcfg["kws"], lexicon)
        except Exception:
            log.exception("stop-word KWS failed to load - the service will report down")
            health_state.set_down("kws", "kws_load_error")
    app.state.lexicon, app.state.router, app.state.bus, app.state.health = lexicon, router, bus, health_state

    inner_lifespan = app.router.lifespan_context  # create_app's: model warm-up + idle unload

    @asynccontextmanager
    async def lifespan(a):
        async with inner_lifespan(a):
            bus.bind(asyncio.get_running_loop())
            period = 1.0 / max(1.0, float(wcfg["heartbeat_hz"]))

            async def heartbeat():
                while True:
                    bus.publish(health_state.heartbeat())
                    await asyncio.sleep(period)

            tasks = [asyncio.create_task(heartbeat())]
            idle_s = float((cfg.get("server") or {}).get("idle_unload_s") or 0)
            if long_stt is not None and idle_s > 0:
                async def reaper():  # same idle rule as the engine's models
                    while True:
                        await asyncio.sleep(min(30.0, max(5.0, idle_s / 4)))
                        await asyncio.to_thread(long_stt.unload_if_idle, idle_s)
                tasks.append(asyncio.create_task(reaper()))
            try:
                yield
            finally:
                for t in tasks:
                    t.cancel()
                bus.close()

    app.router.lifespan_context = lifespan

    # ---- debug REST --------------------------------------------------------------------
    @app.get("/wheelchair/health", dependencies=[Depends(auth)])
    async def health():
        return {
            "service": "tsasr-wheelchair",
            "t": time.time(),
            "uptime_s": round(time.time() - started, 1),
            "state_file": resolve_path(cfg.get("state_file", "")),
            "profiles": [p["id"] for p in engine.store.list()],
            "wheelchair": wcfg,
            "event_subscribers": bus.subscribers,
            "stt_long": long_stt.describe() if long_stt is not None else None,
            **health_state.snapshot(),
        }

    @app.get("/wheelchair/lexicon", dependencies=[Depends(auth)])
    async def get_lexicon():
        lexicon.maybe_reload()
        return lexicon.summary()

    @app.post("/wheelchair/match", dependencies=[Depends(auth)])
    async def match(body: MatchBody):
        """Debug: which event would this transcript produce? (audio is assumed to have started just now)"""
        now = time.time()
        res = router.route(body.text, body.lang, body.speaker_score, now - body.age_ms / 1000.0, now,
                           context=body.context)
        return {"decision": res.decision, "event": res.event}

    # ---- command enrollment (§4.2): each control word recorded 3-5 times ------------------
    @app.get("/wheelchair/commands/{pid}", dependencies=[Depends(auth)])
    async def list_commands(pid: str):
        try:
            return {"profile": pid, "samples": voices.summary(pid)}
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.post("/wheelchair/commands/{pid}/{intent}", dependencies=[Depends(auth)])
    async def add_command(pid: str, intent: str, file: UploadFile = File(...)):
        """One clip = the command said once (e.g. "左转"), by the enrolled person, in a quiet place."""
        data = await file.read()
        try:
            return await run_in_threadpool(lambda: voices.add(pid, intent, load_audio_bytes(data)))
        except (ValueError, KeyError) as e:
            raise HTTPException(400, str(e).strip("'\""))

    @app.delete("/wheelchair/commands/{pid}", dependencies=[Depends(auth)])
    async def delete_commands(pid: str, intent: Optional[str] = None):
        try:
            return {"deleted": await run_in_threadpool(voices.delete, pid, intent)}
        except ValueError as e:
            raise HTTPException(400, str(e))

    # ---- events out --------------------------------------------------------------------
    @app.websocket("/ws/events")
    async def ws_events(ws: WebSocket, token_q: Optional[str] = Query(None, alias="token")):
        await ws.accept()
        if not ws_token_ok(token_q):
            await ws.close(code=4401)
            return
        q = bus.subscribe()
        await ws.send_json({"type": "hello", "service": "tsasr-wheelchair", "t": round(time.time(), 3),
                            "heartbeat_hz": wcfg["heartbeat_hz"]})

        async def drain():  # notices the disconnect even when no events flow
            try:
                while (await ws.receive())["type"] != "websocket.disconnect":
                    pass
            except Exception:
                pass

        reader = asyncio.create_task(drain())
        try:
            while True:
                getter = asyncio.create_task(q.get())
                done, _ = await asyncio.wait({getter, reader}, return_when=asyncio.FIRST_COMPLETED)
                if getter not in done:
                    getter.cancel()
                    break
                await ws.send_text(json.dumps(getter.result(), ensure_ascii=False))
        except Exception:
            pass
        finally:
            bus.unsubscribe(q)
            reader.cancel()

    # ---- audio in ----------------------------------------------------------------------
    source_ids = count(1)

    @app.websocket("/ws/wheelchair/audio")
    async def ws_audio(ws: WebSocket, profile: Optional[str] = None, language: Optional[str] = None,
                       ts: int = 1, token_q: Optional[str] = Query(None, alias="token")):
        await ws.accept()
        if not ws_token_ok(token_q):
            await ws.send_json({"type": "error", "message": "bad or missing token"})
            await ws.close(code=4401)
            return
        profile = profile or wcfg.get("profile") or (cfg.get("openai") or {}).get("default_profile")
        if not profile:
            await ws.send_json({"type": "error", "message": "no profile: pass ?profile= or set wheelchair.profile"})
            await ws.close(code=4400)
            return
        sid = next(source_ids)
        memo = FastStopMemo()
        try:
            sess = await asyncio.to_thread(WheelchairSession, engine, profile, router, bus, health_state, sid,
                                           language, memo, gate, long_stt)
            detector = StopDetector(kws_backends) if kws_backends else None
        except Exception as e:
            await ws.send_json({"type": "error", "message": f"{type(e).__name__}: {e}"})
            await ws.close(code=4400)
            return

        engine.session_opened()
        health_state.source_opened(sid)
        in_q: "queue.Queue" = queue.Queue()
        kws_q: "queue.Queue" = queue.Queue()

        def worker():  # VAD -> speaker -> STT -> lexicon; one thread keeps audio order, never blocks the loop
            while True:
                item = in_q.get()
                if item is None:
                    break
                try:
                    if item is _FLUSH:
                        sess.flush()
                    else:
                        sess.feed_pcm16(*item)
                except Exception:
                    log.exception("wheelchair session error")
                    health_state.fault("pipeline_error")

        def kws_worker():  # stop-word fast path: its own thread, so a slow STT call never delays a stop
            lag_key = f"kws_lagging_{sid}"
            while True:
                item = kws_q.get()
                if item is None:
                    break
                pcm, t_first = item
                try:
                    audio = pcm16_to_float(pcm)
                    if t_first is None:
                        t_first = time.time() - audio.size / SAMPLE_RATE
                    for lang, phrase, t_end in detector.feed(audio, t_first):
                        memo.add(t_end)
                        ev = fast_stop_event(lang, phrase, t_end, int(wcfg["ttl_ms"]))
                        if ev is not None:
                            log.info("fast stop: %s (%s)", phrase, lang)
                            bus.publish(ev)
                    # still behind real time by more than 0.3 s? the stop path is too slow on this machine
                    if time.time() - (t_first + audio.size / SAMPLE_RATE) > 0.3 and kws_q.qsize() > 2:
                        health_state.fault("kws_lagging")
                    health_state.set_down(f"kws_{sid}", None)
                except Exception:
                    log.exception("stop-word KWS failed")
                    health_state.set_down(f"kws_{sid}", "kws_error")
            health_state.set_down(f"kws_{sid}", None)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        kws_thread = None
        if detector is not None:
            kws_thread = threading.Thread(target=kws_worker, daemon=True)
            kws_thread.start()

        def put(item):
            in_q.put(item)
            if kws_thread is not None:
                kws_q.put(item)
        await ws.send_json({"type": "ready", "profile": profile, "source": sid, "timestamps": bool(ts)})
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                data = msg.get("bytes")
                if data:
                    if ts:
                        if len(data) <= _TS.size:
                            continue
                        put((data[_TS.size:], _TS.unpack_from(data)[0]))
                    else:
                        put((data, None))
                elif msg.get("text"):
                    try:
                        ctl = json.loads(msg["text"])
                    except ValueError:
                        continue
                    if ctl.get("type") == "flush":
                        in_q.put(_FLUSH)
                    elif ctl.get("type") == "context":
                        sess.context = bool(ctl.get("awaiting_confirm"))
        except WebSocketDisconnect:
            pass
        finally:
            health_state.source_closed(sid)
            engine.session_closed()
            in_q.put(_FLUSH)
            in_q.put(None)
            kws_q.put(None)
            await asyncio.to_thread(thread.join)
            await asyncio.to_thread(sess.close)  # let pending dialogue transcriptions finish
            if kws_thread is not None:
                await asyncio.to_thread(kws_thread.join)

    _move_static_mount_last(app)
    return app


def main(argv=None):
    ap = argparse.ArgumentParser(description="Wheelchair voice-command server (target speaker ASR add-on)")
    ap.add_argument("--config", default=None, help="default: config_wheelchair.yaml")
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--ssl", action="store_true", help="serve HTTPS using server.ssl_certfile/ssl_keyfile")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_wheelchair_config(args.config)
    s, w = cfg.get("server") or {}, cfg["wheelchair"]
    kw = {}
    if args.ssl:
        if not (s.get("ssl_certfile") and s.get("ssl_keyfile")):
            raise SystemExit("--ssl needs server.ssl_certfile and server.ssl_keyfile")
        kw = {"ssl_certfile": resolve_path(s["ssl_certfile"]), "ssl_keyfile": resolve_path(s["ssl_keyfile"])}
    host = args.host or w["host"]
    port = args.port or int(w["port"])
    _check_port_free(host, port)
    app = create_wheelchair_app(cfg)
    uvicorn.run(app, host=host, port=port, log_level="info", **kw)

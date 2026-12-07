# NOTE: deliberately no `from __future__ import annotations` - FastAPI inspects the
# real annotations of the endpoint functions.
"""OpenAI-compatible speech-to-text API that only transcribes the enrolled target speaker.

    POST /v1/audio/transcriptions   (multipart: file, model, language, response_format)
    GET  /v1/models                 (one entry per enrolled profile)
    GET  /v1/profiles               (enrolled speakers with name / duration / dates / model id)
    POST /v1/profiles               (multipart: file, profile, name, append) enroll or re-enroll a speaker
    POST /v1/profiles/active        (multipart/form: profile; empty clears) choose the speaker for "tsasr-active"
    DELETE /v1/profiles/{id}        remove a speaker

Served by run_server_openai.py next to the web UI (same port, same engine). Point any client that
supports a custom OpenAI STT endpoint at  http://<host>:8001/v1
`model` selects the voice profile:  "tsasr-alice" or "alice" -> profile `alice`;
"tsasr-active" -> the active profile, switchable at run time in the web UI or via POST /v1/profiles/active
(so a client with a fixed model id follows the switch without a restart);
anything else (e.g. "whisper-1") -> the default profile (openai.default_profile / --profile), else the active one.
"""
import asyncio
import logging
import re
from typing import Optional

from fastapi import Depends, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import PlainTextResponse

from .audio import load_audio_bytes
from .base import SAMPLE_RATE
from .engine import ACTIVE_ALIAS

log = logging.getLogger("tsasr.openai")

_CJK = re.compile(r"[　-鿿＀-￯]")
_FORMATS = ("json", "text", "verbose_json")


def _join(texts: list) -> str:
    out = ""
    for t in texts:
        t = t.strip()
        if not t:
            continue
        # no space between CJK text; a space between Latin words
        out = t if not out else out + ("" if _CJK.search(out[-1]) or _CJK.search(t[0]) else " ") + t
    return out


def add_openai_routes(app, engine, cfg: dict, auth, default_profile: Optional[str] = None) -> None:
    """Register /v1/... on `app`. The engine (models, profiles, UI-chosen settings) is the one the web UI
    uses, so whatever is configured there applies to these requests immediately."""
    ocfg = cfg.get("openai") or {}
    fallback_profile = default_profile or ocfg.get("default_profile")
    # one request at a time: models are shared and a tablet can fire several clips quickly
    gate = asyncio.Semaphore(int(ocfg.get("max_concurrent", 1)))

    def pick_profile(model: Optional[str]) -> str:
        m = (model or "").strip()
        if m.removeprefix("tsasr-") == ACTIVE_ALIAS:
            if engine.active_profile:
                return engine.active_profile
            if fallback_profile:
                return fallback_profile
            raise HTTPException(400, "model 'tsasr-active' but no active profile is set: pick one in the web UI "
                                     "or POST /v1/profiles/active (form field `profile`).")
        for cand in (m, m.removeprefix("tsasr-")):
            try:
                if cand and engine.store.exists(cand):
                    return cand
            except ValueError:  # not a valid profile id (e.g. "gpt-4o.transcribe") -> try the default
                pass
        if fallback_profile or engine.active_profile:
            return fallback_profile or engine.active_profile
        raise HTTPException(400, f"no voice profile matches model {model!r}, no default_profile is configured and "
                                 f"no profile is active. Use model='tsasr-<profile>' (see GET /v1/models).")

    @app.get("/v1/models", dependencies=[Depends(auth)])
    async def models():
        data = [{"id": f"tsasr-{p['id'] if isinstance(p, dict) else p}", "object": "model", "owned_by": "tsasr"}
                for p in engine.store.list()]
        if engine.active_profile:
            data.insert(0, {"id": f"tsasr-{ACTIVE_ALIAS}", "object": "model", "owned_by": "tsasr",
                            "profile": engine.active_profile})
        return {"object": "list", "data": data}

    def profile_entry(pid: str) -> dict:
        m = engine.store.meta(pid)
        return {"id": pid, "model": f"tsasr-{pid}", "name": m.get("name", pid),
                "duration_s": m.get("duration_s"), "created": m.get("created"), "updated": m.get("updated"),
                "default": pid == fallback_profile, "active": pid == engine.active_profile}

    def profile_id(raw: str) -> str:
        # accept the model id too ("tsasr-alice" -> "alice"), so clients can pass back what they listed
        pid = (raw or "").strip()
        return pid[len("tsasr-"):] if pid.startswith("tsasr-") and len(pid) > len("tsasr-") else pid

    @app.get("/v1/profiles", dependencies=[Depends(auth)])
    async def list_profiles():
        data = [profile_entry(p["id"]) for p in engine.store.list()]
        return {"object": "list", "default": fallback_profile, "active": engine.active_profile, "data": data}

    @app.post("/v1/profiles/active", dependencies=[Depends(auth)])
    async def set_active(profile: Optional[str] = Form(None)):
        """Choose which speaker model "tsasr-active" transcribes; an empty `profile` clears it."""
        try:
            pid = engine.set_active_profile(profile_id(profile or ""))
        except KeyError as e:
            raise HTTPException(404, str(e))
        except ValueError as e:
            raise HTTPException(400, str(e))
        return {"active": pid, "model": f"tsasr-{ACTIVE_ALIAS}"}

    @app.post("/v1/profiles", dependencies=[Depends(auth)])
    async def enroll_profile(file: UploadFile = File(...), profile: str = Form(...),
                             name: Optional[str] = Form(None), append: bool = Form(False)):
        """Enroll a new target speaker from an uploaded clip (10-30 s of clean single-speaker speech works
        best). Re-using an id replaces that voice, or extends it with append=true."""
        pid = profile_id(profile)
        if pid == ACTIVE_ALIAS:
            raise HTTPException(400, f"'{ACTIVE_ALIAS}' is reserved (model 'tsasr-{ACTIVE_ALIAS}'); pick another profile id")
        data = await file.read()
        if not data:
            raise HTTPException(400, "empty audio file")
        existed = engine.store.exists(pid) if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", pid) else False

        def work():
            return engine.enroll(pid, load_audio_bytes(data), append=append, display_name=name)

        try:
            async with gate:
                result = await run_in_threadpool(work)
        except (ValueError, KeyError) as e:
            raise HTTPException(400, str(e))
        except Exception as e:
            log.exception("enroll failed")
            raise HTTPException(500, f"{type(e).__name__}: {e}")
        log.info("enrolled profile %s (%.1fs speech, %s)", pid, result["speech_seconds"],
                 "appended" if append and existed else "replaced" if existed else "new")
        return {**result, **profile_entry(pid), "created_new": not existed}

    @app.delete("/v1/profiles/{pid}", dependencies=[Depends(auth)])
    async def delete_profile(pid: str):
        pid = profile_id(pid)
        try:
            if not engine.store.exists(pid):
                raise HTTPException(404, f"profile {pid!r} not found")
            await run_in_threadpool(engine.delete_profile, pid)
        except ValueError as e:
            raise HTTPException(400, str(e))
        return {"deleted": pid}

    @app.post("/v1/audio/transcriptions", dependencies=[Depends(auth)])
    async def transcribe(file: UploadFile = File(...), model: Optional[str] = Form(None),
                         language: Optional[str] = Form(None), prompt: Optional[str] = Form(None),
                         response_format: str = Form("json"), temperature: Optional[float] = Form(None)):
        if response_format not in _FORMATS:
            raise HTTPException(400, f"response_format must be one of {', '.join(_FORMATS)}")
        profile = pick_profile(model)
        data = await file.read()
        if not data:
            raise HTTPException(400, "empty audio file")

        def work():
            audio = load_audio_bytes(data)
            engine.refresh_profile(profile)
            pipe = engine.new_session(profile, language or None)
            return audio.size / SAMPLE_RATE, pipe.process_audio(audio)

        try:
            async with gate:
                duration, events = await run_in_threadpool(work)
        except KeyError as e:
            raise HTTPException(404, str(e))
        except Exception as e:
            log.exception("transcription failed")
            raise HTTPException(500, f"{type(e).__name__}: {e}")

        done = [e for e in events if e["type"] == "transcript"]
        text = _join([e["text"] for e in done])
        if response_format == "text":
            return PlainTextResponse(text)
        if response_format == "json":
            return {"text": text}
        return {
            "task": "transcribe", "language": next((e["language"] for e in done if e.get("language")), language),
            "duration": round(duration, 2), "text": text,
            "segments": [{"id": i, "start": e["t0"], "end": e["t1"], "text": e["text"], "score": e["score"]}
                         for i, e in enumerate(done)],
            "rejected": [{"start": e["t0"], "end": e["t1"], "reason": e["reason"], "score": e["score"]}
                         for e in events if e["type"] == "rejected"],
        }

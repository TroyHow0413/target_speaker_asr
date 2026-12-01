"""Config for the wheelchair server: `config_wheelchair.yaml` names a base config (normally the shared
`config.yaml`) and only overrides what differs, so model presets are not duplicated."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Optional

import yaml

from ..config import ROOT, load_config

DEFAULT_CONFIG = ROOT / "config_wheelchair.yaml"

# Used when config_wheelchair.yaml does not set them.
WHEELCHAIR_DEFAULTS = {
    "port": 8020,
    "host": "0.0.0.0",
    "heartbeat_hz": 5,
    "ttl_ms": 1000,
    "lexicon": "lexicon.yaml",
    "speaker_threshold": 0.6,   # stricter gate for direction words; separate from the shared similarity_threshold
    "command_threshold": 0.6,   # direction word vs. that word's enrolled clips (mean of top-2 similarities)
    "short_command_s": 1.5,     # utterances up to this long are speaker-checked by the short-command gate
    "stt_long": None,           # config.yaml stt preset for sentences that go to the LLM (e.g. whisper_large_v3); null = shared STT
    "profile": None,            # default voice profile for /ws/wheelchair/audio (else openai.default_profile)
    "audio_timeout_s": 1.0,     # no audio chunk for this long -> heartbeat "down"
    "degraded_hold_s": 10.0,    # a speaker/STT failure keeps the state "degraded" this long
    "event_log": None,          # JSONL file of every non-heartbeat event (offline analysis), e.g. models/wheelchair_events.jsonl
    "kws": None,                # list of streaming stop-word models (tsasr/wheelchair/kws.py); none -> heartbeat "down"
}


def _merge(base: dict, over: dict) -> dict:
    """Recursive dict merge; values in `over` win, lists are replaced, not appended."""
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_wheelchair_config(path: Optional[str] = None) -> dict:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        over = yaml.safe_load(f) or {}
    base_name = over.pop("base_config", "config.yaml")
    base_path = Path(base_name)
    if not base_path.is_absolute():
        base_path = path.parent / base_path
    cfg = _merge(load_config(str(base_path)), over)
    cfg["wheelchair"] = _merge(WHEELCHAIR_DEFAULTS, cfg.get("wheelchair") or {})
    return cfg

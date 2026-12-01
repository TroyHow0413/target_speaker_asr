"""Wheelchair voice-command add-on (see AUDIO_WORKSPACE_SPEC.md).

Everything here is additive: it reuses Engine / Pipeline / backends from `tsasr` and is started by its own
entry point (`run_server_wheelchair.py`) with its own config, so the existing servers are unaffected.
"""

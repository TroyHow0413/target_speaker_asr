# `/stt-enroll` for opencode-voice

`stt-enroll.patch` adds speaker enrollment to [`@renjfk/opencode-voice`](https://github.com/renjfk/opencode-voice)
v1.0.0 (MIT). It changes only `index.js` and `lib/stt.js`.

* **`/stt-enroll`**: asks for a speaker name, records with the same microphone as `ctrl+r`, and uploads the clip to
  `POST {sttEndpoint}/profiles` when you press `ctrl+r` or run `/stt-enroll` again (`/stt-stop` cancels). On success the
  plugin switches to the new `tsasr-<name>` model right away. Works from the home screen too; no session needed.
* **`/stt-model`** now also lists `tsasr-*` models. The stock plugin only showed ids containing `whisper`.

Speak alone for 10-30 s. The server rejects clips with less than `enrollment.min_speech_seconds` of speech and warns
when the clip seems to contain more than one voice. Names may use letters, digits, `_` and `-`; spaces become `_`, and
the typed text is kept as the display name. Re-using a name replaces that speaker's voice.

Needs a server with the `/v1/profiles` endpoints (`tsasr/openai_server.py`).

## Apply

Back up the plugin folder first, then run this in the plugin folder (the one with `index.js` and `lib/`):

```powershell
git apply --check D:\path\to\target_speaker_asr\integrations\opencode-voice\stt-enroll.patch
git apply D:\path\to\target_speaker_asr\integrations\opencode-voice\stt-enroll.patch
```

`--check` fails if your copy was edited around the same lines. In that case apply the hunks by hand, or give the patch
to your coding agent to merge. Restart the opencode TUI afterwards.

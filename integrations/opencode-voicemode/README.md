# Hands-free voice for opencode with VoiceMode

[VoiceMode](https://github.com/mbailey/voicemode) (MIT, tested with 9.2.1) is an MCP server with a `converse` tool:
it records until you stop talking, sends the clip to an OpenAI-compatible STT endpoint (our tsasr server) and returns
the text to the agent. The `/voice` command in this folder makes the agent call `converse` again after every answer,
so you keep talking without pressing record/stop.

It is turn-based: while the agent is thinking or answering, nothing is recorded (no queue).

```
mic -> VoiceMode (local VAD, stops after 3 s of silence) -> wav -> tsasr /v1/audio/transcriptions
    -> text -> opencode agent -> answer -> /voice tells it to call converse again
```

Files in this folder:

| File | Goes to (Windows) | Goes to (WSL / Linux) |
|---|---|---|
| `opencode.json` | `%USERPROFILE%\.config\opencode\opencode.json` | `~/.config/opencode/opencode.json` |
| `voice.md` | `%USERPROFILE%\.config\opencode\command\voice.md` | `~/.config/opencode/command/voice.md` |

If `opencode.json` already exists, merge only the `mcp.voicemode` block into it.

## Windows or WSL?

Install it **where you run opencode**, and only there. VoiceMode is started by opencode, so a VoiceMode in WSL is
useless to an opencode on Windows and the other way round.

* **Windows (recommended)**: the microphone is used directly, `scripts\start_tunnel.bat` works as is, and this setup
  was tested on Windows.
* **WSL**: only if you already run opencode inside WSL. Audio goes through WSLg (one more layer that can break), and
  WSL cannot reach a tunnel opened on Windows unless you turn on mirrored networking.

Installing both does no harm, but you then keep two configs in sync and debug two microphone paths.

---

## Install on Windows

You need opencode already installed (`opencode --version`).

### 1. uv and VoiceMode

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Open a new PowerShell, then download VoiceMode once (so opencode does not time out on its first start):

```powershell
uvx --from voice-mode==9.2.1 voicemode --version
```

Expected: `VoiceMode, version 9.2.1`.

### 2. Config files

```powershell
New-Item -ItemType Directory -Force "$env:USERPROFILE\.config\opencode\command"
```

```powershell
Copy-Item .\integrations\opencode-voicemode\opencode.json "$env:USERPROFILE\.config\opencode\opencode.json"
```

```powershell
Copy-Item .\integrations\opencode-voicemode\voice.md "$env:USERPROFILE\.config\opencode\command\voice.md"
```

(Run these from the repo root. Skip the `opencode.json` copy and merge by hand if you already have one.)

Then edit `opencode.json`:

* `VOICEMODE_STT_MODEL`: leave it at `tsasr-active`. The server then transcribes whichever voice is picked as
  active in its web page (step 4), and you switch speakers there without restarting opencode. Put
  `tsasr-<profile>` here instead only if this computer must always use one fixed voice.
* `VOICEMODE_STT_BASE_URLS`: keep `http://127.0.0.1:8001/v1` when you use the SSH tunnel; put the server address
  here if you reach it directly.

### 3. Microphone

Settings -> System -> Sound -> Input: pick the real microphone as the default. VoiceMode has no device option; it
always records from the Windows default input. Also check Settings -> Privacy & security -> Microphone ->
"Let desktop apps access your microphone" is on.

### 4. STT server

Start `scripts\start_tunnel.bat` and keep the window open. Then:

```powershell
curl.exe http://127.0.0.1:8001/v1/models
```

Open **http://127.0.0.1:8001** in a browser (the server's web page, through the same tunnel). Under
"Target voice":

* **Active profile**: pick your voice. This is what `tsasr-active` transcribes; the line below the picker confirms
  it (`API model "tsasr-active" → <name>`).
* Not enrolled yet: type an id in "New / update profile id", press **● Record voice**, speak alone for 15-30 s,
  press **■ Stop & save**. The new voice becomes the active one.

Then `curl.exe http://127.0.0.1:8001/v1/models` lists `tsasr-active` first (with the profile it points to).

### 5. Run

```powershell
opencode mcp list
```

Expected: `✓ voicemode connected`. Start opencode, type `/voice`, talk, then stay silent for 3 s. Say
"结束语音" / "stop voice" to leave voice mode.

## Switching speakers and enrolling new ones

With `VOICEMODE_STT_MODEL=tsasr-active` nothing on the opencode side changes:

* **Switch**: pick another voice under "Active profile" in the web page. It applies from the next sentence; no
  restart. Without the browser: `curl.exe -F profile=alice http://127.0.0.1:8001/v1/profiles/active`
  (empty `profile=` clears it).
* **Enroll**: record in the web page as in step 4, or upload a clip:
  `curl.exe -F file=@me.wav -F profile=alice -F name=Alice http://127.0.0.1:8001/v1/profiles`, then make it active.
* The choice is stored on the server (`models/active_state.json`) and survives a server restart. It is shared:
  every client that sends `tsasr-active` follows it.
* `active` itself is reserved and cannot be used as a profile id.

Needs a server with this feature (run `git pull` on the server and restart it). On an older server
`tsasr-active` answers 400 "no voice profile matches"; use `tsasr-<profile>` there.

---

## Install on WSL (only if opencode runs in WSL)

Needs WSL2 with WSLg (Windows 11). The Windows microphone settings in step 3 above still apply.

```bash
ls /mnt/wslg/PulseServer
```

If that file is missing, run `wsl --update` then `wsl --shutdown` in Windows PowerShell.

```bash
sudo apt update && sudo apt install -y libportaudio2 portaudio19-dev libasound2-plugins pulseaudio-utils ffmpeg
```

Check that the microphone reaches WSL (you should hear yourself):

```bash
pactl list sources short
```

```bash
parecord --channels=1 -d RDPSource /tmp/t.wav & sleep 3; kill $!; paplay /tmp/t.wav
```

Install uv and VoiceMode:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.bashrc
```

```bash
uvx --from voice-mode==9.2.1 voicemode --version
```

Config files go to `~/.config/opencode/` (same content). Open the tunnel **inside WSL** and keep it running:

```bash
ssh -p 122 -N -o ServerAliveInterval=30 -L 8001:localhost:8001 troy@10.66.129.247
```

(Or set `networkingMode=mirrored` under `[wsl2]` in `%USERPROFILE%\.wslconfig`, run `wsl --shutdown`, and use the
Windows tunnel.) opencode itself must also be installed inside WSL. Then `opencode mcp list` and `/voice` as above.

---

## Debugging, one layer at a time

Go down the list and stop at the first layer that fails.

### Layer 1: STT server reachable

```powershell
curl.exe http://127.0.0.1:8001/v1/models
```

* Connection refused: tunnel not running, or port 8001 used by something else.
* `tsasr-active` not listed: no voice is active yet (pick one in the web page), or the server is older than
  this feature.

### Layer 2: microphone

```powershell
uvx --from voice-mode==9.2.1 voicemode diag devices
```

The default input must be your real microphone. Names like `CABLE Output (VB-Audio ...)`, `Stereo Mix` or a virtual
array record silence or system sound.

### Layer 3: VoiceMode alone, without opencode

This is the most useful test. Set the same variables as in `opencode.json` for this PowerShell window, plus
`VOICEMODE_SAVE_AUDIO` so every recording is kept:

```powershell
$env:PYTHONUTF8="1"; $env:VOICEMODE_STT_BASE_URLS="http://127.0.0.1:8001/v1"; $env:VOICEMODE_STT_MODEL="tsasr-active"; $env:VOICEMODE_STT_AUDIO_FORMAT="wav"; $env:VOICEMODE_SKIP_TTS="true"; $env:VOICEMODE_SILENCE_THRESHOLD_MS="3000"; $env:VOICEMODE_SAVE_AUDIO="true"
```

```powershell
uvx --from voice-mode==9.2.1 voicemode converse --skip-tts -d 20 --skip-conch
```

Talk after `Listening ...` appears (it takes a few seconds), then stay silent. The last line shows what was heard.

| Last line / log | Meaning | Fix |
|---|---|---|
| `No speech detected` | VoiceMode's own VAD heard nothing | Layer 2 (wrong mic), mic muted, too far away |
| `400 ... no active profile is set` | nothing picked as active | Pick a voice in the web page (step 4) |
| `400 ... no voice profile matches model` | wrong model id, or a server without `tsasr-active` | Use an id from Layer 1, or update the server |
| Connection error to 8001 | Server not reachable | Layer 1 |
| Recorded, but empty text | tsasr rejected your voice (speaker filter) or STT heard nothing | Check the saved clip below |
| Your words | Everything works; go to Layer 4 | |

Recordings are saved in `%USERPROFILE%\.voicemode\audio\`. Play the newest one to hear what VoiceMode really sent.
To see why tsasr dropped it, send that clip yourself and look at `rejected` (speaker score below the threshold):

```powershell
curl.exe -F "file=@$env:USERPROFILE\.voicemode\audio\<file>.wav" -F model=tsasr-active -F response_format=verbose_json http://127.0.0.1:8001/v1/audio/transcriptions
```

If your voice is rejected, re-enroll on this microphone, or lower `pipeline.similarity_threshold` on the server.

### Layer 4: MCP inside opencode

```powershell
opencode mcp list
```

* `failed` / timeout: run `uvx --from voice-mode==9.2.1 voicemode --version` once by hand (first download is slow),
  then restart opencode.
* opencode log: `%USERPROFILE%\.local\share\opencode\log\` (newest file).
* VoiceMode log: `%USERPROFILE%\.voicemode\logs\`. Add `"VOICEMODE_DEBUG": "true"` to the `environment` block for
  detailed logs and saved audio.

Any change to `opencode.json` needs an opencode restart.

### Layer 5: the `/voice` loop

* The agent answers once and stops listening: the model ignored the instruction. Say or type "继续语音" or run
  `/voice` again; stronger models follow the loop better.
* It keeps answering background noise: raise the server's speaker threshold, or use a closer microphone.

## Tuning

| Variable | Value here | Effect |
|---|---|---|
| `VOICEMODE_SILENCE_THRESHOLD_MS` | `3000` | silence that ends your turn; 3000-5000 for long sentences with pauses |
| `VOICEMODE_DEFAULT_LISTEN_DURATION` | `120` | longest single turn, seconds |
| `VOICEMODE_VAD_AGGRESSIVENESS` | (default 3) | 0-3; lower if quiet speech is cut off, higher in noise |
| `VOICEMODE_STT_AUDIO_FORMAT` | `wav` | read by soundfile on the server, no ffmpeg needed |
| `VOICEMODE_SKIP_TTS` | `true` | text answers only; TTS (spoken answers, barge-in) comes later |
| `PYTHONUTF8` | `1` | see below |

## Chinese Windows only

On a Windows set to Chinese, VoiceMode reads its files in GBK: `voicemode converse` and `voicemode deps` crash on
their bundled YAML. Fix once:

1. Run `uvx --from voice-mode==9.2.1 voicemode --version` once so `%USERPROFILE%\.voicemode\voicemode.env` exists.
2. Convert that file to UTF-8:
   ```powershell
   $f="$env:USERPROFILE\.voicemode\voicemode.env"; $t=[IO.File]::ReadAllText($f,[Text.Encoding]::GetEncoding(936)); [IO.File]::WriteAllText($f,$t,(New-Object Text.UTF8Encoding $false))
   ```
3. Always set `PYTHONUTF8=1` (already in `opencode.json` and the Layer 3 command).

English Windows and WSL do not need this; `PYTHONUTF8=1` is harmless there.

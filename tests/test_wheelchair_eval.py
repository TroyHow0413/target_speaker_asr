"""Dataset tool + offline evaluator, end to end with the fake tone backends.

    python tests/test_wheelchair_eval.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

import fake_backends as fb  # noqa: E402
from tsasr.base import SAMPLE_RATE  # noqa: E402


def clip(parts):
    rng = np.random.default_rng(len(parts))
    out = [fb.tone(f, s) if f else np.zeros(int(s * SAMPLE_RATE), np.float32) for f, s in parts]
    a = np.concatenate([np.zeros(int(0.5 * SAMPLE_RATE), np.float32)] + out + [np.zeros(SAMPLE_RATE // 2, np.float32)])
    return (a + 0.001 * rng.standard_normal(a.size)).astype(np.float32)


def write(root: Path, rel: str, audio) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(p), audio, SAMPLE_RATE, subtype="PCM_16")


def main():
    tmp = Path(tempfile.mkdtemp())
    fails = []

    def check(name, cond, detail=""):
        print(("ok   " if cond else "FAIL ") + name + ("" if cond else f"   {detail}"), flush=True)
        if not cond:
            fails.append(name)

    try:
        ds = tmp / "ds"
        write(ds, "enroll/target.wav", clip([(280, 3.0)]))
        for i in range(3):
            write(ds, f"commands/turn_left/{i}.wav", clip([(300, 0.6)]))
        files = {
            "target-a/static/turn_left_zh_01.wav": 300, "target-a/static/turn_right_en_01.wav": 360,
            "target-a/static/stop_zh_01.wav": 320, "target-a/static/none_zh_01.wav": 340,
            "target-a/moving/turn_left_zh_02.wav": 300,
            "other-b/static/turn_left_zh_01.wav": 600, "other-b/static/stop_zh_01.wav": 620,
            "other-b/static/none_zh_01.wav": 640,
        }
        for rel, hz in files.items():
            write(ds, rel, clip([(hz, 0.8 if hz not in (320, 620) else 0.6)]))
        (ds / "notes.txt").write_text("not audio - must be ignored")
        write(ds, "badname/whatever.wav", clip([(300, 0.5)]))

        py = sys.executable
        env = {**os.environ, "PYTHONPATH": str(ROOT / "tests"), "PYTHONIOENCODING": "utf-8"}
        r = subprocess.run([py, str(ROOT / "scripts/wheelchair_dataset.py"), "manifest", str(ds)],
                           capture_output=True, text=True, env=env)
        man = [json.loads(x) for x in (ds / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
        check("manifest: every correctly named clip, nothing else", len(man) == len(files), (r.stdout, r.stderr))
        tl = next(m for m in man if m["file"] == "target-a/static/turn_left_zh_01.wav")
        check("manifest: fields parsed from the path", tl == {"file": "target-a/static/turn_left_zh_01.wav",
              "role": "target", "speaker": "a", "condition": "static", "intent": "turn_left", "lang": "zh",
              "snr": None}, tl)
        check("manifest: badly named file reported", "skipped 1" in r.stderr, r.stderr)

        r = subprocess.run([py, str(ROOT / "scripts/wheelchair_dataset.py"), "mix", str(ds), "--snr", "10", "0",
                            "--synthetic", "motor", "wind"], capture_output=True, text=True, env=env)
        mixed = [json.loads(x) for x in (ds / "manifest_mixed.jsonl").read_text(encoding="utf-8").splitlines()]
        check("mix: clean + 2 SNRs per clip", len(mixed) == 3 * len(files), (len(mixed), r.stderr))
        m10 = next(m for m in mixed if m.get("snr") == 10 and m["intent"] == "turn_left" and m["role"] == "target")
        a = sf.read(str(ds / m10["file"]))[0]
        c = sf.read(str(ds / "target-a/static/turn_left_zh_01.wav"))[0]
        n = a - c
        snr = 10 * np.log10(np.mean(c[np.abs(c) > 0.1] ** 2) / np.mean(n ** 2))
        check("mix: noise level matches the requested SNR", abs(snr - 10) < 1.5, snr)

        cfg = tmp / "cfg.yaml"
        cfg.write_text(f"""base_config: {(ROOT / 'config_wheelchair.yaml').as_posix()}
plugins: [fake_backends]
use: {{vad: energy, speaker: fake_tone, stt: fake_tone, denoiser: none}}
pipeline: {{min_silence_ms: 400, similarity_threshold: 0.5}}
enrollment: {{min_speech_seconds: 1.0}}
wheelchair:
  event_log: null
  stt_long: null
  kws: [{{name: fake_tone, lang: zh}}]
""", encoding="utf-8")
        r = subprocess.run([py, str(ROOT / "scripts/eval_wheelchair.py"), str(ds), "--config", str(cfg),
                            "--manifest", str(ds / "manifest_mixed.jsonl")], capture_output=True, text=True, env=env)
        out = ds / "eval"
        check("evaluator ran and wrote its files", r.returncode == 0 and all((out / f).exists() for f in
              ("report.md", "report.json", "clips.jsonl", "scores.csv")), r.stderr[-2000:])
        rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
        clean = rep["by_snr"]["clean"]
        print(json.dumps(rep["metrics"], ensure_ascii=False), "\n", json.dumps(rep["by_snr"], ensure_ascii=False))
        check("clean: every target command correct, no stop missed",
              clean["command_accuracy"] == 1.0 and clean["stop_miss_rate"] == 0.0, clean)
        clips = [json.loads(x) for x in (out / "clips.jsonl").read_text(encoding="utf-8").splitlines()]
        cl = {c["file"]: c["result"]["outcome"] for c in clips}
        check("clean outcomes per clip", cl["target-a/static/turn_left_zh_01.wav"] == "correct"
              and cl["target-a/moving/turn_left_zh_02.wav"] == "correct"
              and cl["other-b/static/turn_left_zh_01.wav"] == "rejected"
              and cl["other-b/static/stop_zh_01.wav"] == "stop_hit"
              and cl["target-a/static/none_zh_01.wav"] == "quiet", cl)
        lat = [c["result"].get("latency_ms") for c in clips if c["snr"] is None and c["result"]["outcome"] == "correct"]
        check("direction latency reconstructed: silence wait + processing, under 800 ms",
              lat and all(300 <= x < 800 for x in lat), lat)
        stop_lat = [c["result"]["latency_ms"] for c in clips if c["snr"] is None and c["intent"] == "stop"]
        check("fast stop fires before the word ends (fake KWS at 0.3 s of a 0.6 s word)",
              stop_lat and all(x < 0 for x in stop_lat), stop_lat)
        sw = rep["sweep"]["command_score"]
        check("threshold sweep: command scores separate target (1.0) from bystander (0.0)",
              sw["eer"] and sw["eer"]["far"] == 0 and sw["eer"]["frr"] == 0, sw.get("eer"))
        sp = rep["sweep"]["profile_score"]
        row = next(t for t in sp["table"] if t["threshold"] == 0.6)
        check("threshold sweep: profile score 0.55 of the short 左转 fails at 0.6 (as designed)",
              row["frr"] > 0, row)
        md = (out / "report.md").read_text(encoding="utf-8")
        check("report.md has the §6 table and the sweep", "Bystander direction word accepted (FAR)" in md
              and "Lowest threshold with FAR ≤ 1%" in md, md[:500])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("\nFAILED: " + ", ".join(fails) if fails else "\nall passed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

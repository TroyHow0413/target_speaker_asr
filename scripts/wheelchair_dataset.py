"""Evaluation dataset tools for the wheelchair voice service (AUDIO_WORKSPACE_SPEC.md §6).

Folder convention (record into these folders, one utterance per file, any audio format ffmpeg/soundfile reads):

    <dataset>/
      enroll/target.wav                      5-30 s of the target person (bilingual), for the voice profile
      commands/<intent>/*.wav                optional: the target saying each command once per file (§4.2)
      <role>-<speaker>/<condition>/<intent>_<lang>_<anything>.wav
          role       target | other
          condition  static | moving | ... (free text; optional folder level)
          intent     stop | turn_left | turn_right | forward | backward | confirm | cancel | none
                     (none = ordinary speech / TV that must not trigger anything)
          lang       zh | en | ms | mix

    e.g. target-troy/static/turn_left_zh_01.wav, other-amy/moving/stop_en_03.wav, other-tv/static/none_zh_01.wav

Commands:
    python scripts/wheelchair_dataset.py manifest <dataset>                -> <dataset>/manifest.jsonl
    python scripts/wheelchair_dataset.py mix <dataset> --snr 10 5 0 [--noise noise_dir | --synthetic motor wind]
        -> <dataset>/mixed/... + <dataset>/manifest_mixed.jsonl (clean rows + one row per clip and SNR)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from tsasr.audio import load_audio_bytes  # noqa: E402
from tsasr.base import SAMPLE_RATE  # noqa: E402
from tsasr.wheelchair.lexicon import INTENTS  # noqa: E402

AUDIO_EXT = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".webm", ".opus"}
SKIP_DIRS = {"enroll", "commands", "mixed", "noise"}


def parse_clip(root: Path, f: Path):
    rel = f.relative_to(root).parts
    if len(rel) < 2 or rel[0] in SKIP_DIRS:
        return None
    role, _, speaker = rel[0].partition("-")
    if role not in ("target", "other") or not speaker:
        return None
    condition = rel[1] if len(rel) >= 3 else "static"
    stem = f.stem.split("_")
    if len(stem) < 2:
        return None
    # intents contain "_" (turn_left): take the longest known intent prefix
    for n in (2, 1):
        intent = "_".join(stem[:n])
        if intent in INTENTS or intent == "none":
            lang = stem[n] if len(stem) > n else "zh"
            return {"file": str(f.relative_to(root)).replace("\\", "/"), "role": role, "speaker": speaker,
                    "condition": condition, "intent": intent, "lang": lang, "snr": None}
    return None


def build_manifest(root: Path) -> list:
    rows, skipped = [], []
    for f in sorted(root.rglob("*")):
        if f.is_file() and f.suffix.lower() in AUDIO_EXT:
            r = parse_clip(root, f)
            if r:
                rows.append(r)
            elif f.relative_to(root).parts[0] not in SKIP_DIRS:
                skipped.append(str(f.relative_to(root)))
    if skipped:
        print(f"skipped {len(skipped)} files that do not follow the naming convention, e.g. {skipped[:3]}",
              file=sys.stderr)
    return rows


def load(path: Path) -> np.ndarray:
    return load_audio_bytes(path.read_bytes())


def speech_power(audio: np.ndarray) -> float:
    """Mean power of the 20 ms frames within 35 dB of the loudest one (ignores leading/trailing silence)."""
    n = SAMPLE_RATE // 50
    fr = audio[: audio.size // n * n].reshape(-1, n)
    if not fr.size:
        return 1e-8
    p = (fr ** 2).mean(axis=1)
    return float(p[p > p.max() * 10 ** (-3.5)].mean() + 1e-12)


def synthetic_noise(kind: str, seconds: float, rng) -> np.ndarray:
    n = int(seconds * SAMPLE_RATE)
    white = rng.standard_normal(n).astype(np.float32)
    if kind == "motor":  # hum with harmonics + brown noise, slowly wobbling speed
        t = np.arange(n) / SAMPLE_RATE
        f0 = 90 * (1 + 0.05 * np.sin(2 * np.pi * 0.3 * t))
        phase = 2 * np.pi * np.cumsum(f0) / SAMPLE_RATE
        hum = sum(np.sin(k * phase) / k for k in range(1, 8))
        brown = np.cumsum(white)
        brown -= np.convolve(brown, np.ones(400) / 400, mode="same")
        x = hum / np.abs(hum).max() + 0.5 * brown / (np.abs(brown).max() + 1e-9)
    elif kind == "wind":  # pink-ish noise with gusts
        spec = np.fft.rfft(white)
        f = np.fft.rfftfreq(n, 1 / SAMPLE_RATE)
        spec /= np.sqrt(np.maximum(f, 20.0))
        x = np.fft.irfft(spec, n) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.2 * np.arange(n) / SAMPLE_RATE))
    else:
        raise ValueError(f"unknown synthetic noise {kind!r} (motor | wind)")
    return (x / (np.sqrt(np.mean(x ** 2)) + 1e-9)).astype(np.float32)


def noise_for(noises: list, seconds: float, rng):
    """Pick a noise source and a random excerpt of the right length (looped if too short)."""
    name, src = noises[rng.integers(len(noises))]
    n = int(seconds * SAMPLE_RATE)
    if src.size < n:
        src = np.tile(src, int(np.ceil(n / src.size)) + 1)
    start = int(rng.integers(0, src.size - n + 1))
    return name, src[start:start + n]


def mix(root: Path, snrs, noise_dir=None, synthetic=None, seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    noises = []
    if noise_dir:
        for f in sorted(Path(noise_dir).rglob("*")):
            if f.is_file() and f.suffix.lower() in AUDIO_EXT:
                a = load(f)
                noises.append((f.stem, a / (np.sqrt(np.mean(a ** 2)) + 1e-9)))
    for kind in synthetic or []:
        noises.append((kind, synthetic_noise(kind, 60.0, rng)))
    if not noises:
        raise SystemExit("no noise: pass --noise <dir with recordings> and/or --synthetic motor wind")
    rows = build_manifest(root)
    out_rows = list(rows)
    for r in rows:
        clean = load(root / r["file"])
        p = speech_power(clean)
        for snr in snrs:
            name, nz = noise_for(noises, clean.size / SAMPLE_RATE, rng)
            noisy = clean + nz * np.sqrt(p / 10 ** (snr / 10))
            peak = np.abs(noisy).max()
            if peak > 0.99:
                noisy = noisy * (0.99 / peak)
            rel = Path("mixed") / f"snr{snr:g}" / Path(r["file"]).with_suffix(".wav")
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(root / rel), noisy.astype(np.float32), SAMPLE_RATE, subtype="PCM_16")
            out_rows.append({**r, "file": str(rel).replace("\\", "/"), "snr": snr, "noise": name})
    return out_rows


def write_jsonl(path: Path, rows: list) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("dataset")
    x = sub.add_parser("mix")
    x.add_argument("dataset")
    x.add_argument("--snr", type=float, nargs="+", default=[10.0, 5.0, 0.0])
    x.add_argument("--noise", default=None, help="folder of real noise recordings (wheelchair motor, corridor ...)")
    x.add_argument("--synthetic", nargs="*", default=None, help="motor and/or wind (stand-ins until real noise exists)")
    x.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    root = Path(a.dataset)
    if a.cmd == "manifest":
        rows = build_manifest(root)
        write_jsonl(root / "manifest.jsonl", rows)
        print(f"{len(rows)} clips -> {root / 'manifest.jsonl'}")
    else:
        rows = mix(root, a.snr, a.noise, a.synthetic, a.seed)
        write_jsonl(root / "manifest_mixed.jsonl", rows)
        print(f"{len(rows)} rows (clean + mixed) -> {root / 'manifest_mixed.jsonl'}")


if __name__ == "__main__":
    main()

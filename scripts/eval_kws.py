"""Offline check of the stop-word fast path (AUDIO_WORKSPACE_SPEC.md §4.1) on wav files.

    python scripts/eval_kws.py clips/*.wav [--config config_wheelchair.yaml] [--snr 10]

Every file is padded with silence (0.5 s before, 1.5 s after) and fed in 100 ms chunks exactly like a live
source. For each file it prints whether a stop fired, which phrase, and the delay from the end of speech
(last loud sample) to the detection point in the audio - the model's own latency, without network or
queueing. Name files with "neg" in them for clips that must NOT trigger. --snr adds white noise.
"""
import argparse
import glob
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from tsasr.audio import load_audio_bytes  # noqa: E402
from tsasr.base import SAMPLE_RATE  # noqa: E402
from tsasr.config import resolve_path  # noqa: E402
from tsasr.wheelchair.config import load_wheelchair_config  # noqa: E402
from tsasr.wheelchair.kws import StopDetector, build_kws  # noqa: E402
from tsasr.wheelchair.lexicon import Lexicon  # noqa: E402


def speech_end(audio: np.ndarray) -> float:
    """Seconds: end of the last 20 ms frame louder than -35 dB below the clip's peak frame."""
    n = SAMPLE_RATE // 50
    frames = audio[: audio.size // n * n].reshape(-1, n)
    db = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9)
    loud = np.nonzero(db > db.max() - 35)[0]
    return (loud[-1] + 1) * n / SAMPLE_RATE if loud.size else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--config", default=None)
    ap.add_argument("--snr", type=float, default=None, help="add white noise at this SNR (dB)")
    a = ap.parse_args()

    cfg = load_wheelchair_config(a.config)
    w = cfg["wheelchair"]
    if not w.get("kws"):
        raise SystemExit("wheelchair.kws is not configured")
    backends = build_kws(w["kws"], Lexicon(resolve_path(w["lexicon"])))
    files = sorted({f for pat in a.files for f in glob.glob(pat)})
    rng = np.random.default_rng(0)
    rows, delays, proc = [], [], []
    for f in files:
        audio = load_audio_bytes(Path(f).read_bytes())
        if a.snr is not None:
            p = float(np.mean(audio[np.abs(audio) > 1e-4] ** 2)) if np.any(np.abs(audio) > 1e-4) else 1e-6
            audio = audio + rng.standard_normal(audio.size).astype(np.float32) * np.sqrt(p / 10 ** (a.snr / 10))
        pad0, pad1 = np.zeros(SAMPLE_RATE // 2, np.float32), np.zeros(int(1.5 * SAMPLE_RATE), np.float32)
        x = np.concatenate([pad0, audio, pad1]).astype(np.float32)
        end = 0.5 + speech_end(audio)
        det = StopDetector(backends)
        hits, step = [], SAMPLE_RATE // 10
        t_proc = time.perf_counter()
        for i in range(0, x.size, step):
            hits += det.feed(x[i:i + step], i / SAMPLE_RATE)  # t_first = position in seconds
        proc.append((time.perf_counter() - t_proc) / (x.size / SAMPLE_RATE))
        neg = "neg" in Path(f).name
        if hits:
            lang, phrase, t = hits[0]
            d = (t - end) * 1000
            if not neg:
                delays.append(d)
            ok = "FALSE ALARM" if neg else "hit"
            rows.append(f"{Path(f).name:24s} {ok:12s} {phrase} ({lang})  {d:+5.0f} ms vs end of speech"
                        + (f"  [{len(hits)} hits]" if len(hits) > 1 else ""))
        else:
            rows.append(f"{Path(f).name:24s} {'ok (silent)' if neg else 'MISSED':12s}")
    print("\n".join(rows))
    if delays:
        d = np.array(delays)
        print(f"\ndetection delay after end of speech: median {np.median(d):.0f} ms, max {d.max():.0f} ms "
              f"(P95 needs more clips)")
    print(f"processing speed: {1 / np.mean(proc):.0f}x real time per source")


if __name__ == "__main__":
    main()

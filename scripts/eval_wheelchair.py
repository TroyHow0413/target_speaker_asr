"""Offline evaluation against AUDIO_WORKSPACE_SPEC.md §6 (see tsasr/wheelchair/evaluate.py for the method).

    python scripts/eval_wheelchair.py <dataset> [--manifest manifest_mixed.jsonl] [--config config_wheelchair.yaml]
                                      [--out <dataset>/eval] [--limit N]

Needs <dataset>/enroll/target.wav (voice profile) and optionally <dataset>/commands/<intent>/*.wav; build the
manifest first with scripts/wheelchair_dataset.py. Uses a temporary profile - the shared profiles are not touched.
Writes report.md, report.json, clips.jsonl (every clip's events and outcome) and scores.csv (speaker scores).
"""
import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tsasr.audio import load_audio_bytes  # noqa: E402
from tsasr.base import SAMPLE_RATE  # noqa: E402
from tsasr.wheelchair.config import load_wheelchair_config  # noqa: E402
from tsasr.wheelchair.evaluate import (DIRECTION, TARGETS, Evaluator, classify, summarize,  # noqa: E402
                                       sweep)


def fmt(v, pct=False):
    if v is None:
        return "–"
    return f"{100 * v:.1f}%" if pct else (f"{v:.0f}" if isinstance(v, float) else str(v))


def render(rep: dict, cfg: dict, dataset: str) -> str:
    m, ck, w = rep["metrics"], rep["checks"], cfg["wheelchair"]
    pct = {"command_accuracy_static", "command_accuracy_moving", "far", "frr", "stop_miss_rate"}
    names = {
        "command_accuracy_static": "Command accuracy, target, static",
        "command_accuracy_moving": "Command accuracy, target, moving / other conditions",
        "far": "Bystander direction word accepted (FAR)", "frr": "Target direction word refused by speaker check (FRR)",
        "stop_miss_rate": "Stop word missed (target + bystander)", "stop_latency_p95_ms": "Stop latency P95 (ms)",
        "direction_latency_p95_ms": "Direction latency P95 (ms)",
        "false_stops_per_hour": "False stops per hour of ordinary speech",
        "false_directions_per_hour": "False direction commands per hour of ordinary speech",
    }
    lines = [f"# Wheelchair voice evaluation", "",
             f"Dataset `{dataset}` · {rep['n_clips']} clips · {time.strftime('%Y-%m-%d %H:%M')}  ",
             f"Models: STT `{cfg['use']['stt']}`, speaker `{cfg['use']['speaker']}`, VAD `{cfg['use']['vad']}`, "
             f"long STT `{w.get('stt_long')}`, KWS {'on' if w.get('kws') else '**off**'}  ",
             f"Thresholds: speaker {w['speaker_threshold']}, command {w['command_threshold']}, "
             f"pipeline similarity {cfg['pipeline'].get('similarity_threshold')}  ",
             f"Command clips enrolled: {rep['command_clips'] or 'none'}  ",
             f"Processing speed: {rep['realtime_factor_min']:.1f}x real time (slowest clip; must stay > 1 live)", "",
             "| Metric | Result | Target | |", "|---|---|---|---|"]
    for k, label in names.items():
        tgt = TARGETS.get(k)
        tg = "–" if not tgt else ("≥ " if tgt[0] == "min" else "≤ ") + (f"{100 * tgt[1]:.0f}%" if k in pct else f"{tgt[1]:.0f}")
        ok = ck.get(k)
        lines.append(f"| {label} | {fmt(m[k], k in pct)} | {tg} | {'' if ok is None else ('pass' if ok else '**FAIL**')} |")
    c = rep["counts"]
    lines += ["", f"Clips: {c['target_direction']} target direction ({c['target_direction_static']} static), "
                  f"{c['other_direction']} bystander direction, {c['stop']} stop, {c['none']} ordinary "
                  f"({c['none_hours'] * 60:.1f} min).", "", "## By command length", "",
              "| Speech length | FRR | FAR | n target | n bystander |", "|---|---|---|---|---|"]
    for k, v in rep["by_duration"].items():
        lines.append(f"| {k} | {fmt(v['frr'], True)} | {fmt(v['far'], True)} | {v['n_target']} | {v['n_other']} |")
    lines += ["", "## By noise", "", "| Noise | Command accuracy | Stop miss rate | n |", "|---|---|---|---|"]
    for k, v in rep["by_snr"].items():
        lines.append(f"| {k} | {fmt(v['command_accuracy'], True)} | {fmt(v['stop_miss_rate'], True)} | {v['n']} |")
    for key, title in (("profile_score", "profile similarity (speaker_threshold)"),
                       ("command_score", "command-clip similarity (command_threshold)")):
        s = rep["sweep"][key]
        lines += ["", f"## Speaker check alone: {title}", ""]
        if not s["table"]:
            lines.append(f"Not enough data ({s['n_target']} target / {s['n_other']} bystander clips with a score).")
            continue
        e, best = s["eer"], s["lowest_threshold_meeting_far"]
        lines.append(f"{s['n_target']} target / {s['n_other']} bystander clips. EER ≈ {100 * e['far']:.1f}% at "
                     f"{e['threshold']}. Lowest threshold with FAR ≤ 1%: "
                     + (f"{best['threshold']} (FRR {100 * best['frr']:.1f}%)." if best else "none in range."))
        lines += ["", "| Threshold | FAR | FRR |", "|---|---|---|"]
        lines += [f"| {r['threshold']} | {100 * r['far']:.1f}% | {100 * r['frr']:.1f}% |" for r in s["table"]]
    lines += ["", "## Outcomes", "", ", ".join(f"{k}: {v}" for k, v in rep["outcomes"].items()), "",
              "Latency is reconstructed (audio position + processing time) and assumes processing keeps up with "
              "real time. Network and microphone buffering are not included."]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("--manifest", default=None, help="default: manifest_mixed.jsonl if present, else manifest.jsonl")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=None, help="only the first N clips (quick check)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    root = Path(a.dataset)
    man = Path(a.manifest) if a.manifest else (root / "manifest_mixed.jsonl" if (root / "manifest_mixed.jsonl").exists()
                                                else root / "manifest.jsonl")
    rows = [json.loads(x) for x in man.read_text(encoding="utf-8").splitlines() if x.strip()][: a.limit]
    enroll = root / "enroll" / "target.wav"
    if not enroll.exists():
        raise SystemExit(f"missing {enroll}")
    cfg = load_wheelchair_config(a.config)
    out = Path(a.out) if a.out else root / "eval"
    out.mkdir(parents=True, exist_ok=True)

    ev = Evaluator(cfg, load_audio_bytes(enroll.read_bytes()), str(root / "commands"))
    try:
        rtf = []
        for i, r in enumerate(rows, 1):
            audio = load_audio_bytes((root / r["file"]).read_bytes())
            res = ev.run_clip(audio)
            r["clip_s"] = audio.size / SAMPLE_RATE
            r["result"] = classify(r, res)
            r["events"] = res["events"]
            rtf.append(res["realtime_factor"])
            if r["intent"] in DIRECTION:
                r["scores"] = ev.speaker_scores(audio, r["intent"])
            print(f"[{i}/{len(rows)}] {r['file']}: {r['result']['outcome']}", flush=True)
        rep = summarize(rows)
        rep.update({"n_clips": len(rows), "realtime_factor_min": min(rtf) if rtf else 0.0,
                    "command_clips": ev.n_command_clips,
                    "sweep": {k: sweep(rows, k) for k in ("profile_score", "command_score")}})
    finally:
        ev.close()

    (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "report.md").write_text(render(rep, cfg, str(root)), encoding="utf-8")
    with open(out / "clips.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "scores.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["file", "role", "speaker", "condition", "snr", "intent", "duration_s", "profile_score",
                     "command_score", "outcome"])
        for r in rows:
            s = r.get("scores") or {}
            if s:
                wr.writerow([r["file"], r["role"], r["speaker"], r["condition"], r.get("snr"), r["intent"],
                             s["duration_s"], s["profile_score"], s["command_score"], r["result"]["outcome"]])
    print(f"\nreport: {out / 'report.md'}")
    fails = [k for k, v in rep["checks"].items() if v is False]
    print("all §6 targets with data met" if not fails else "below target: " + ", ".join(fails))


if __name__ == "__main__":
    main()

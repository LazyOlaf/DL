#!/usr/bin/env python3
"""Evaluate audio-to-VAD models on IEMOCAP VAD annotations."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

from dlchat.affect import AffectModel


@dataclass(frozen=True)
class Sample:
    path: Path
    valence: float
    arousal: float
    dominance: float


_LINE_RE = re.compile(
    r"^\[(?P<start>[\d.]+)\s+-\s+(?P<end>[\d.]+)\]\s+"
    r"(?P<utt>\S+)\s+(?P<label>\S+)\s+\[(?P<vad>[\d.,\s]+)\]"
)


def _scale_1_5(x: float) -> float:
    return max(0.0, min(1.0, (x - 1.0) / 4.0))


def _load_samples(root: Path) -> list[Sample]:
    samples: list[Sample] = []
    for eval_path in root.glob("Session*/dialog/EmoEvaluation/*.txt"):
        session_dir = eval_path.parents[2].name
        with eval_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line.startswith("["):
                    continue
                match = _LINE_RE.match(line)
                if not match:
                    continue
                utt = match.group("utt")
                vad_raw = match.group("vad")
                parts = [p.strip() for p in vad_raw.split(",")]
                if len(parts) != 3:
                    continue
                try:
                    v1, a1, d1 = (float(parts[0]), float(parts[1]), float(parts[2]))
                except ValueError:
                    continue
                v, a, d = _scale_1_5(v1), _scale_1_5(a1), _scale_1_5(d1)
                dialog = "_".join(utt.split("_")[:-1])
                wav_path = root / session_dir / "sentences" / "wav" / dialog / f"{utt}.wav"
                if wav_path.exists():
                    samples.append(Sample(path=wav_path, valence=v, arousal=a, dominance=d))
    return samples


def _mae(vals: list[float]) -> float:
    return float(np.mean([abs(v) for v in vals])) if vals else float("nan")


def _rmse(vals: list[float]) -> float:
    return float(math.sqrt(np.mean([v * v for v in vals]))) if vals else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate audio VAD models on IEMOCAP")
    parser.add_argument("--iemocap-root", default="IEMOCAP_full_release")
    parser.add_argument("--models", default="")
    parser.add_argument("--max-samples", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    model_ids = [m.strip() for m in args.models.split(",") if m.strip()]
    if not model_ids:
        model_ids = [
            "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim",
            "superb/wav2vec2-base-superb-er",
            "superb/hubert-base-superb-er",
            "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition",
        ]

    root = Path(args.iemocap_root)
    all_samples = _load_samples(root)
    if not all_samples:
        raise SystemExit("No samples found. Check IEMOCAP path.")

    rng = random.Random(args.seed)
    samples = all_samples
    if args.max_samples > 0 and len(all_samples) > args.max_samples:
        samples = rng.sample(all_samples, args.max_samples)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) if args.out else Path("runs") / f"audio_vad_eval_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "models": model_ids,
        "iemocap_root": str(root),
        "samples": len(samples),
        "seed": args.seed,
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    rows = []
    summary_rows = []

    for model_id in model_ids:
        try:
            model = AffectModel(model_id=model_id, device="auto")
        except Exception as exc:
            summary_rows.append({"model": model_id, "error": str(exc)})
            continue

        gold_v, gold_a, gold_d = [], [], []
        pred_v, pred_a, pred_d = [], [], []

        for sample in samples:
            audio, sr = sf.read(sample.path, dtype="float32", always_2d=False)
            if audio.ndim > 1:
                audio = audio[:, 0]
            pred = model.predict(audio, sample_rate=sr)
            rows.append(
                {
                    "model": model_id,
                    "path": str(sample.path),
                    "gold_valence": float(sample.valence),
                    "gold_arousal": float(sample.arousal),
                    "gold_dominance": float(sample.dominance),
                    "pred_valence": float(pred.valence),
                    "pred_arousal": float(pred.arousal),
                    "pred_dominance": float(pred.dominance),
                }
            )
            gold_v.append(sample.valence)
            gold_a.append(sample.arousal)
            gold_d.append(sample.dominance)
            pred_v.append(pred.valence)
            pred_a.append(pred.arousal)
            pred_d.append(pred.dominance)

        dv = [p - g for p, g in zip(pred_v, gold_v)]
        da = [p - g for p, g in zip(pred_a, gold_a)]
        dd = [p - g for p, g in zip(pred_d, gold_d)]
        summary_rows.append(
            {
                "model": model_id,
                "mae_valence": _mae(dv),
                "mae_arousal": _mae(da),
                "mae_dominance": _mae(dd),
                "rmse_valence": _rmse(dv),
                "rmse_arousal": _rmse(da),
                "rmse_dominance": _rmse(dd),
                "mae_mean": _mae(dv + da + dd),
            }
        )

    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")

    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames: list[str] = []
        for row in summary_rows:
            for key in row.keys():
                if key not in fieldnames:
                    fieldnames.append(key)
        if not fieldnames:
            fieldnames = ["model", "error"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    candidates = [r for r in summary_rows if "mae_mean" in r]
    if candidates:
        best = sorted(candidates, key=lambda r: r["mae_mean"])[0]
        (out_dir / "best_audio_vad.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
        print(f"Best audio-VAD model: {best['model']}")
    else:
        print("No audio-VAD results to select best model.")

    print(f"Results written to: {out_dir}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compare pretrained vs LoRA audio-VAD on test split."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from peft import PeftModel
from transformers import AutoConfig, AutoFeatureExtractor, AutoModel, AutoModelForAudioClassification


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def _mae(vals: list[float]) -> float:
    return float(np.mean([abs(v) for v in vals])) if vals else float("nan")


def _rmse(vals: list[float]) -> float:
    return float(math.sqrt(np.mean([v * v for v in vals]))) if vals else float("nan")


def _predict_lora(base, head, extractor, wav_path: str) -> tuple[float, float, float]:
    audio, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio[:, 0]
    inputs = extractor([audio], sampling_rate=16000, return_tensors="pt", padding=True)
    with torch.no_grad():
        outputs = base.base_model.model(**inputs)
        hidden = outputs.last_hidden_state.mean(dim=1)
        preds = head(hidden).squeeze(0).numpy()
    v, a, d = [max(0.0, min(1.0, float(x))) for x in preds]
    return v, a, d


def _predict_pretrained(model, extractor, wav_path: str) -> tuple[float, float, float]:
    audio, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio[:, 0]
    inputs = extractor([audio], sampling_rate=16000, return_tensors="pt", padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits.squeeze(0).numpy()
    v, a, d = [max(0.0, min(1.0, float(x))) for x in logits[:3]]
    return v, a, d


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare audio-VAD pretrained vs LoRA")
    parser.add_argument("--data", default="runs/iemocap_audio_vad.jsonl")
    parser.add_argument("--test-sessions", default="Session5")
    parser.add_argument("--base-model", default="superb/wav2vec2-base-superb-er")
    parser.add_argument("--lora-adapter", default="runs/audio_vad_lora_20260120_055808/adapter")
    parser.add_argument("--lora-head", default="runs/audio_vad_lora_20260120_055808/head.pt")
    parser.add_argument("--out", default="runs/audio_vad_compare.csv")
    args = parser.parse_args()

    rows = _load_jsonl(Path(args.data))
    test_sessions = {s.strip() for s in args.test_sessions.split(",") if s.strip()}
    test_rows = [r for r in rows if r.get("session") in test_sessions]

    # pretrained
    config = AutoConfig.from_pretrained(args.base_model)
    extractor = AutoFeatureExtractor.from_pretrained(args.base_model)
    pretrained = AutoModelForAudioClassification.from_pretrained(args.base_model, config=config)
    pretrained.eval()

    # LoRA
    base = AutoModel.from_pretrained(args.base_model, config=config)
    base.enable_input_require_grads = lambda: None
    base = PeftModel.from_pretrained(base, args.lora_adapter)
    head = torch.nn.Linear(getattr(config, "hidden_size", 768), 3)
    head.load_state_dict(torch.load(args.lora_head, map_location="cpu"))
    base.eval()
    head.eval()

    metrics = []
    for name, predictor in [
        ("pretrained", lambda row: _predict_pretrained(pretrained, extractor, row["wav_path"])),
        ("lora", lambda row: _predict_lora(base, head, extractor, row["wav_path"])),
    ]:
        dv, da, dd = [], [], []
        for row in test_rows:
            v, a, d = predictor(row)
            dv.append(v - row["valence"])
            da.append(a - row["arousal"])
            dd.append(d - row["dominance"])
        metrics.append(
            {
                "model": name,
                "mae_valence": _mae(dv),
                "mae_arousal": _mae(da),
                "mae_dominance": _mae(dd),
                "rmse_valence": _rmse(dv),
                "rmse_arousal": _rmse(da),
                "rmse_dominance": _rmse(dd),
                "mae_mean": _mae(dv + da + dd),
                "samples": len(test_rows),
            }
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0].keys()))
        writer.writeheader()
        writer.writerows(metrics)

    print(f"Wrote comparison to {out_path}")


if __name__ == "__main__":
    main()

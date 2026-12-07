#!/usr/bin/env python3
"""Compare pretrained vs LoRA text-VAD on test split."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer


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


def _predict(model, tokenizer, text: str) -> tuple[float, float, float]:
    inputs = tokenizer(text, return_tensors="pt", truncation=True)
    with torch.no_grad():
        logits = model(**inputs).logits.squeeze(0).cpu().numpy()
    v, a, d = [max(0.0, min(1.0, float(x))) for x in logits[:3]]
    return v, a, d


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare text-VAD pretrained vs LoRA")
    parser.add_argument("--data", default="runs/iemocap_text_vad.jsonl")
    parser.add_argument("--test-sessions", default="Session5")
    parser.add_argument("--base-model", default="j-hartmann/emotion-english-distilroberta-base")
    parser.add_argument("--lora-adapter", default="runs/text_vad_lora_20260120_054742/adapter")
    parser.add_argument("--out", default="runs/text_vad_compare.csv")
    args = parser.parse_args()

    rows = _load_jsonl(Path(args.data))
    test_sessions = {s.strip() for s in args.test_sessions.split(",") if s.strip()}
    test_rows = [r for r in rows if r.get("session") in test_sessions]

    config = AutoConfig.from_pretrained(args.base_model)
    config.num_labels = 3
    config.problem_type = "regression"
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)

    base_model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, config=config, ignore_mismatched_sizes=True
    )
    base_model.eval()

    lora_base = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, config=config, ignore_mismatched_sizes=True
    )
    lora_model = PeftModel.from_pretrained(lora_base, args.lora_adapter)
    lora_model.eval()

    metrics = []
    for name, model in [("pretrained", base_model), ("lora", lora_model)]:
        dv, da, dd = [], [], []
        for row in test_rows:
            v, a, d = _predict(model, tokenizer, row["text"])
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

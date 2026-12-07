#!/usr/bin/env python3
"""Evaluate text-to-VAD models against gold text VAD in the benchmark scenarios."""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np

from dlchat.text_vad import PRETRAINED_TEXT_VAD_MODELS, TextVADModel
from testbench_vad_conversations import SCENARIOS


def _mae(vals: list[float]) -> float:
    return float(np.mean([abs(v) for v in vals])) if vals else float("nan")


def _rmse(vals: list[float]) -> float:
    return float(math.sqrt(np.mean([v * v for v in vals]))) if vals else float("nan")


def _corr(a: list[float], b: list[float]) -> float:
    if len(a) < 2:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate text-VAD models")
    parser.add_argument("--models", default="")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    model_ids = [m.strip() for m in args.models.split(",") if m.strip()]
    if not model_ids:
        model_ids = list(PRETRAINED_TEXT_VAD_MODELS.values())

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) if args.out else Path("runs") / f"text_vad_eval_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "models": model_ids,
        "device": args.device,
        "scenarios": [asdict(s) for s in SCENARIOS],
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    rows = []
    summary_rows = []

    for model_id in model_ids:
        model = TextVADModel(model_id=model_id, device=args.device, scale="auto")
        gold_v = []
        gold_a = []
        gold_d = []
        pred_v = []
        pred_a = []
        pred_d = []

        for scenario_id, scenario in enumerate(SCENARIOS, 1):
            for turn_idx, turn in enumerate((scenario.turn1, scenario.turn2), 1):
                gv, ga, gd = turn.text_vad
                pred = model.predict(turn.text)
                rows.append(
                    {
                        "model": model_id,
                        "scenario_id": scenario_id,
                        "scenario_name": scenario.name,
                        "turn": turn_idx,
                        "text": turn.text,
                        "gold_valence": float(gv),
                        "gold_arousal": float(ga),
                        "gold_dominance": float(gd),
                        "pred_valence": float(pred.valence),
                        "pred_arousal": float(pred.arousal),
                        "pred_dominance": float(pred.dominance),
                    }
                )
                gold_v.append(gv)
                gold_a.append(ga)
                gold_d.append(gd)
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
                "corr_valence": _corr(pred_v, gold_v),
                "corr_arousal": _corr(pred_a, gold_a),
                "corr_dominance": _corr(pred_d, gold_d),
                "mae_mean": _mae(dv + da + dd),
            }
        )

    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")

    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    best = sorted(summary_rows, key=lambda r: r["mae_mean"])[0]
    (out_dir / "best_text_vad.json").write_text(json.dumps(best, indent=2), encoding="utf-8")

    print(f"Results written to: {out_dir}")
    print(f"Best text-VAD model: {best['model']}")


if __name__ == "__main__":
    main()

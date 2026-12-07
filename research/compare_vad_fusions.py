#!/usr/bin/env python3
"""Compare multiple audio/text VAD fusion strategies on IEMOCAP test split."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from peft import PeftModel
from transformers import AutoConfig, AutoFeatureExtractor, AutoModel, AutoModelForSequenceClassification, AutoTokenizer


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


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _get_transcripts(root: Path) -> dict[str, str]:
    transcript_re = re.compile(r"^(?P<utt>\S+)\s+\[[^\]]+\]:\s+(?P<text>.+)$")
    texts: dict[str, str] = {}
    for path in root.glob("Session*/dialog/transcriptions/*.txt"):
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                m = transcript_re.match(line.strip())
                if m:
                    texts[m.group("utt")] = m.group("text")
    return texts


def _predict_text(model, tokenizer, text: str) -> tuple[float, float, float]:
    inputs = tokenizer(text, return_tensors="pt", truncation=True)
    with torch.no_grad():
        logits = model(**inputs).logits.squeeze(0).cpu().numpy()
    return tuple(_clip01(float(x)) for x in logits[:3])


def _predict_audio(base, head, extractor, wav_path: str) -> tuple[float, float, float]:
    audio, _ = sf.read(wav_path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio[:, 0]
    inputs = extractor([audio], sampling_rate=16000, return_tensors="pt", padding=True)
    with torch.no_grad():
        outputs = base.base_model.model(**inputs)
        hidden = outputs.last_hidden_state.mean(dim=1)
        preds = head(hidden).squeeze(0).numpy()
    return tuple(_clip01(float(x)) for x in preds[:3])


def _best_weight(audio: np.ndarray, text: np.ndarray, gold: np.ndarray) -> float:
    diff = audio - text
    denom = np.sum(diff * diff)
    if denom == 0:
        return 0.5
    w = float(np.sum(diff * (gold - text)) / denom)
    return max(0.0, min(1.0, w))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare VAD fusion strategies")
    parser.add_argument("--audio-data", default="runs/iemocap_audio_vad.jsonl")
    parser.add_argument("--test-sessions", default="Session5")
    parser.add_argument("--text-base", default="j-hartmann/emotion-english-distilroberta-base")
    parser.add_argument("--text-adapter", default="runs/text_vad_lora_20260120_060811/adapter")
    parser.add_argument("--audio-base", default="superb/wav2vec2-base-superb-er")
    parser.add_argument("--audio-adapter", default="runs/audio_vad_lora_20260120_071010/adapter")
    parser.add_argument("--audio-head", default="runs/audio_vad_lora_20260120_071010/head.pt")
    parser.add_argument("--out", default="runs/vad_fusion_compare.csv")
    args = parser.parse_args()

    rows = _load_jsonl(Path(args.audio_data))
    test_sessions = {s.strip() for s in args.test_sessions.split(",") if s.strip()}
    test_rows = [r for r in rows if r.get("session") in test_sessions]

    transcripts = _get_transcripts(Path("IEMOCAP_full_release"))

    # Load LoRA text model
    text_config = AutoConfig.from_pretrained(args.text_base)
    text_config.num_labels = 3
    text_config.problem_type = "regression"
    text_base = AutoModelForSequenceClassification.from_pretrained(
        args.text_base, config=text_config, ignore_mismatched_sizes=True
    )
    text_model = PeftModel.from_pretrained(text_base, args.text_adapter)
    text_model.eval()
    text_tokenizer = AutoTokenizer.from_pretrained(args.text_adapter)

    # Load LoRA audio model + head
    audio_config = AutoConfig.from_pretrained(args.audio_base)
    audio_extractor = AutoFeatureExtractor.from_pretrained(args.audio_adapter)
    audio_base = AutoModel.from_pretrained(args.audio_base, config=audio_config)
    audio_base.enable_input_require_grads = lambda: None
    audio_base = PeftModel.from_pretrained(audio_base, args.audio_adapter)
    head = torch.nn.Linear(getattr(audio_config, "hidden_size", 768), 3)
    head.load_state_dict(torch.load(args.audio_head, map_location="cpu"))
    audio_base.eval()
    head.eval()

    # Collect predictions
    gold = []
    audio_pred = []
    text_pred = []
    for row in test_rows:
        utt = row["utt"]
        text = transcripts.get(utt)
        if not text:
            continue
        t = _predict_text(text_model, text_tokenizer, text)
        a = _predict_audio(audio_base, head, audio_extractor, row["wav_path"])
        gold.append([row["valence"], row["arousal"], row["dominance"]])
        audio_pred.append(list(a))
        text_pred.append(list(t))

    gold_arr = np.array(gold)
    audio_arr = np.array(audio_pred)
    text_arr = np.array(text_pred)

    methods = {}
    methods["audio_only"] = audio_arr
    methods["text_only"] = text_arr
    methods["avg"] = 0.5 * audio_arr + 0.5 * text_arr
    methods["weighted_0.6"] = 0.6 * audio_arr + 0.4 * text_arr

    # Best global weight
    w_global = _best_weight(audio_arr, text_arr, gold_arr)
    methods["weighted_best"] = w_global * audio_arr + (1 - w_global) * text_arr

    # Per-dimension best weights
    w_dims = []
    per_dim = []
    for i in range(3):
        w = _best_weight(audio_arr[:, i], text_arr[:, i], gold_arr[:, i])
        w_dims.append(w)
        per_dim.append(w * audio_arr[:, i] + (1 - w) * text_arr[:, i])
    methods["weighted_best_per_dim"] = np.stack(per_dim, axis=1)

    # Confidence-weighted (distance from neutral)
    eps = 1e-6
    conf_a = np.abs(audio_arr - 0.5)
    conf_t = np.abs(text_arr - 0.5)
    weights = conf_a / (conf_a + conf_t + eps)
    methods["conf_weighted"] = weights * audio_arr + (1 - weights) * text_arr

    # Linear regression (audio, text, bias) per dimension
    lr_preds = []
    lr_weights = []
    X = np.stack([audio_arr, text_arr, np.ones_like(audio_arr)], axis=2)  # N x 3 dims x 3 feats
    for i in range(3):
        X_i = X[:, i, :]
        y = gold_arr[:, i]
        w, _, _, _ = np.linalg.lstsq(X_i, y, rcond=None)
        lr_weights.append(w.tolist())
        pred = X_i @ w
        lr_preds.append(pred)
    methods["linear_regression"] = np.stack(lr_preds, axis=1)

    # Metrics + per-utterance diffs
    rows_out = []
    per_rows = []
    for idx, row in enumerate(test_rows):
        utt = row["utt"]
        gold_v, gold_a, gold_d = gold_arr[idx].tolist()
        for name, pred in methods.items():
            pv, pa, pd = pred[idx].tolist()
            per_rows.append(
                {
                    "utt": utt,
                    "method": name,
                    "gold_valence": gold_v,
                    "gold_arousal": gold_a,
                    "gold_dominance": gold_d,
                    "pred_valence": pv,
                    "pred_arousal": pa,
                    "pred_dominance": pd,
                    "diff_valence": pv - gold_v,
                    "diff_arousal": pa - gold_a,
                    "diff_dominance": pd - gold_d,
                }
            )

    for name, pred in methods.items():
        pred = np.clip(pred, 0.0, 1.0)
        diffs = pred - gold_arr
        dv, da, dd = diffs[:, 0], diffs[:, 1], diffs[:, 2]
        rows_out.append(
            {
                "method": name,
                "mae_valence": _mae(dv.tolist()),
                "mae_arousal": _mae(da.tolist()),
                "mae_dominance": _mae(dd.tolist()),
                "rmse_valence": _rmse(dv.tolist()),
                "rmse_arousal": _rmse(da.tolist()),
                "rmse_dominance": _rmse(dd.tolist()),
                "mae_mean": _mae((dv.tolist() + da.tolist() + dd.tolist())),
                "samples": int(gold_arr.shape[0]),
            }
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(rows_out)

    per_path = out_path.with_name(out_path.stem + "_per_utterance.csv")
    with per_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_rows)

    meta = {
        "weighted_best": w_global,
        "weighted_best_per_dim": w_dims,
        "linear_regression_weights": lr_weights,
    }
    (out_path.parent / "vad_fusion_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Wrote fusion comparison to {out_path}")
    print(f"Wrote per-utterance diffs to {per_path}")


if __name__ == "__main__":
    main()

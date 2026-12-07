#!/usr/bin/env python3
"""Benchmark LLM responses with/without VAD prompting using scenario golds."""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

from dlchat.llm import LLM, LLMConfig, build_llama3_prompt, build_phi2_prompt, build_prompt, build_tinyllama_prompt
from dlchat.clean import strip_vad_mentions
from dlchat.prompts import EMOTION_SYSTEM_PROMPT, PLAIN_SYSTEM_PROMPT, format_vad_context
from dlchat.text_vad import TextVADModel
from testbench_vad_conversations import SCENARIOS


PROMPT_BUILDERS: dict[str, Callable[..., str]] = {
    "phi2": build_phi2_prompt,
    "tinyllama": build_tinyllama_prompt,
    "mistral": build_prompt,
    "llama3": build_llama3_prompt,
}


def _infer_format(model_path: str) -> str:
    name = Path(model_path).name.lower()
    if "phi2" in name or "phi-2" in name:
        return "phi2"
    if "tinyllama" in name:
        return "tinyllama"
    if "mistral" in name:
        return "mistral"
    if "llama3" in name or "llama-3" in name:
        return "llama3"
    return "mistral"


def _metrics(text: str) -> dict[str, float]:
    tokens = [t for t in text.lower().split() if t]
    return {
        "chars": float(len(text)),
        "tokens": float(len(tokens)),
        "questions": float(text.count("?")),
        "exclamations": float(text.count("!")),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LLM benchmark with VAD prompting")
    parser.add_argument("--models", default="models/phi2.gguf,models/tinyllama.gguf,models/mistral.gguf")
    parser.add_argument("--formats", default="")
    parser.add_argument("--n-ctx", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--text-vad-model", default="BenRongey/deberta-v3-base-emobank-vad")
    parser.add_argument("--text-vad-device", default="cpu")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    model_paths = [p.strip() for p in args.models.split(",") if p.strip()]
    formats = [p.strip() for p in args.formats.split(",") if p.strip()]
    if formats and len(formats) != len(model_paths):
        raise SystemExit("If --formats is provided, it must match the number of --models")
    if not formats:
        formats = [_infer_format(p) for p in model_paths]

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) if args.out else Path("runs") / f"llm_vad_benchmark_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "models": model_paths,
        "formats": formats,
        "seed": args.seed,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "text_vad_model": args.text_vad_model,
        "text_vad_device": args.text_vad_device,
        "scenarios": [asdict(s) for s in SCENARIOS],
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    text_vad_model = TextVADModel(model_id=args.text_vad_model, device=args.text_vad_device, scale="auto")

    rows: list[dict[str, Any]] = []

    for model_path, fmt in zip(model_paths, formats):
        llm = LLM(model_path=model_path, n_ctx=args.n_ctx, seed=args.seed)
        builder = PROMPT_BUILDERS[fmt]
        config_llm = LLMConfig(
            seed=args.seed,
            temperature=args.temperature,
            top_p=0.9,
            top_k=40,
            repeat_penalty=1.1,
            max_new_tokens=args.max_tokens,
        )

        for scenario_id, scenario in enumerate(SCENARIOS, 1):
            histories: dict[str, list[tuple[str, str]]] = {
                "no_vad": [],
                "audio_vad": [],
                "text_vad": [],
            }
            prev_audio = None
            prev_text = None

            for turn_idx, turn in enumerate((scenario.turn1, scenario.turn2), 1):
                pred_text = text_vad_model.predict(turn.text)
                conditions = {
                    "no_vad": (PLAIN_SYSTEM_PROMPT, turn.text, None),
                    "audio_vad": (
                        EMOTION_SYSTEM_PROMPT,
                        turn.text,
                        (turn.valence, turn.arousal, turn.dominance, prev_audio),
                    ),
                    "text_vad": (
                        EMOTION_SYSTEM_PROMPT,
                        turn.text,
                        (pred_text.valence, pred_text.arousal, pred_text.dominance, prev_text),
                    ),
                }

                for condition, (system_prompt, user_text, vad_tuple) in conditions.items():
                    if vad_tuple is None:
                        user_block = user_text
                    else:
                        v, a, d, prev = vad_tuple
                        vad_ctx = format_vad_context(
                            v, a, d,
                            prev.valence if prev else None,
                            prev.arousal if prev else None,
                            prev.dominance if prev else None,
                        )
                        user_block = f"{vad_ctx}\n\n{user_text}"

                    prompt = builder(
                        system_prompt=system_prompt,
                        history=histories[condition],
                        user_message=user_block,
                    )
                    response = llm.complete(prompt, config=config_llm)
                    response = strip_vad_mentions(response)

                    row = {
                        "model": model_path,
                        "format": fmt,
                        "scenario_id": scenario_id,
                        "scenario_name": scenario.name,
                        "turn": turn_idx,
                        "condition": condition,
                        "user_text": user_text,
                        "response": response,
                        **_metrics(response),
                    }
                    rows.append(row)
                    histories[condition].append((turn.text, response))

                prev_audio = turn
                prev_text = pred_text

    with (out_dir / "responses.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")

    with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Results written to: {out_dir}")


if __name__ == "__main__":
    main()

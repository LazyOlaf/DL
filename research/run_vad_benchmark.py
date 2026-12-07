#!/usr/bin/env python3
"""
Run VAD conversation benchmarks with/without emotion conditioning, log raw outputs,
compute descriptive stats, and write summaries for research reporting.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
from llama_cpp import Llama

from dlchat.llm import build_phi2_prompt, build_prompt, build_tinyllama_prompt
from testbench_vad_conversations import EMOTION_SYSTEM, PLAIN_SYSTEM, SCENARIOS, vad_to_mood


PROMPT_BUILDERS: dict[str, Callable[..., str]] = {
    "phi2": build_phi2_prompt,
    "tinyllama": build_tinyllama_prompt,
    "mistral": build_prompt,
}

EMPATHY_MARKERS = [
    "i'm sorry",
    "i am sorry",
    "that sounds",
    "i hear you",
    "it makes sense",
    "that must",
    "you're not alone",
    "i'm here",
    "i am here",
    "it's understandable",
    "it is understandable",
    "i can imagine",
]

AI_DISCLOSURES = [
    "as an ai",
    "as a language model",
    "i am an ai",
    "i'm an ai",
    "i am not capable",
    "i do not have feelings",
]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z']+", text.lower())


def _bootstrap_mean(values: list[float], n: int = 1000, seed: int = 42) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    samples = []
    for _ in range(n):
        sample = [values[rng.randrange(len(values))] for _ in range(len(values))]
        samples.append(sum(sample) / len(sample))
    samples.sort()
    lo = samples[int(0.025 * n)]
    hi = samples[int(0.975 * n) - 1]
    return (lo, hi)


def _paired_bootstrap_mean(diffs: list[float], n: int = 1000, seed: int = 42) -> tuple[float, float]:
    return _bootstrap_mean(diffs, n=n, seed=seed)


def _infer_format(model_path: str) -> str:
    name = Path(model_path).name.lower()
    if "phi2" in name or "phi-2" in name:
        return "phi2"
    if "tinyllama" in name:
        return "tinyllama"
    if "mistral" in name:
        return "mistral"
    return "phi2"


def _build_prompt(builder: Callable[..., str], system: str, history: list[tuple[str, str]], user: str) -> str:
    return builder(system_prompt=system, history=history, user_message=user)


def _mood_tag(turn_text: str, v: float, a: float, d: float, prior: str | None, with_emotion: bool) -> str:
    if not with_emotion:
        return turn_text
    mood = vad_to_mood(v, a, d)
    if prior and prior != mood:
        return f"[{mood}, was {prior}] {turn_text}"
    return f"[{mood}] {turn_text}"


def _metrics(response: str, user_text: str) -> dict[str, float]:
    lower = response.lower()
    tokens = _tokenize(response)
    user_tokens = _tokenize(user_text)
    token_set = set(tokens)
    user_set = set(user_tokens)
    union = token_set | user_set
    overlap = (len(token_set & user_set) / len(union)) if union else 0.0
    empathy_count = sum(1 for m in EMPATHY_MARKERS if m in lower)
    ai_disclosure = sum(1 for m in AI_DISCLOSURES if m in lower)
    bracket_leak = 1.0 if re.search(r"\[[^\]]+\]", response) else 0.0
    return {
        "chars": float(len(response)),
        "tokens": float(len(tokens)),
        "unique_tokens": float(len(token_set)),
        "question_marks": float(response.count("?")),
        "empathy_markers": float(empathy_count),
        "ai_disclosure": float(ai_disclosure),
        "overlap_jaccard": float(overlap),
        "bracket_leak": float(bracket_leak),
    }


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _aggregate(
    rows: list[dict[str, Any]],
    group_keys: list[str],
    metric_keys: list[str],
    bootstrap: int,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in group_keys)
        grouped[key].append(row)

    out: list[dict[str, Any]] = []
    for key, items in grouped.items():
        base = {k: v for k, v in zip(group_keys, key)}
        for metric in metric_keys:
            vals = [float(it[metric]) for it in items]
            mean = sum(vals) / len(vals)
            median = float(np.median(vals))
            std = float(np.std(vals))
            ci_lo, ci_hi = _bootstrap_mean(vals, n=bootstrap)
            base[f"{metric}_mean"] = mean
            base[f"{metric}_median"] = median
            base[f"{metric}_std"] = std
            base[f"{metric}_ci_lo"] = ci_lo
            base[f"{metric}_ci_hi"] = ci_hi
        out.append(base)
    return out


def _paired_diffs(rows: list[dict[str, Any]], metric_keys: list[str]) -> list[dict[str, Any]]:
    paired: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
    for row in rows:
        key = (row["model"], row["format"], row["temperature"], row["seed"], row["scenario_id"], row["turn"])
        paired.setdefault(key, {})[row["condition"]] = row

    out: list[dict[str, Any]] = []
    for key, by_cond in paired.items():
        if "with_emotion" not in by_cond or "without_emotion" not in by_cond:
            continue
        a = by_cond["with_emotion"]
        b = by_cond["without_emotion"]
        base = {
            "model": key[0],
            "format": key[1],
            "temperature": key[2],
            "seed": key[3],
            "scenario_id": key[4],
            "turn": key[5],
        }
        for metric in metric_keys:
            base[f"{metric}_diff"] = float(a[metric]) - float(b[metric])
        out.append(base)
    return out


def _summarize_effects(diff_rows: list[dict[str, Any]], metric_keys: list[str], bootstrap: int) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in diff_rows:
        key = (row["model"], row["format"], row["temperature"], row["turn"])
        grouped[key].append(row)

    out: list[dict[str, Any]] = []
    for key, items in grouped.items():
        base = {
            "model": key[0],
            "format": key[1],
            "temperature": key[2],
            "turn": key[3],
        }
        for metric in metric_keys:
            diffs = [float(it[f"{metric}_diff"]) for it in items]
            mean = sum(diffs) / len(diffs)
            ci_lo, ci_hi = _paired_bootstrap_mean(diffs, n=bootstrap)
            base[f"{metric}_diff_mean"] = mean
            base[f"{metric}_diff_ci_lo"] = ci_lo
            base[f"{metric}_diff_ci_hi"] = ci_hi
        out.append(base)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VAD benchmark with logging and stats")
    parser.add_argument("--models", default="models/phi2.gguf,models/tinyllama.gguf")
    parser.add_argument("--formats", default="", help="Comma-separated formats matching models (phi2,tinyllama,mistral)")
    parser.add_argument("--n-ctx", type=int, default=2048)
    parser.add_argument("--seeds", default="1,2,3")
    parser.add_argument("--temperatures", default="0.2,0.7")
    parser.add_argument("--max-tokens", type=int, default=180)
    parser.add_argument("--out", default="")
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()

    model_paths = [p.strip() for p in args.models.split(",") if p.strip()]
    formats = [p.strip() for p in args.formats.split(",") if p.strip()]
    if formats and len(formats) != len(model_paths):
        raise SystemExit("If --formats is provided, it must match the number of --models")
    if not formats:
        formats = [_infer_format(p) for p in model_paths]

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    temperatures = [float(t.strip()) for t in args.temperatures.split(",") if t.strip()]

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) if args.out else Path("runs") / f"vad_benchmark_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "models": model_paths,
        "formats": formats,
        "n_ctx": args.n_ctx,
        "seeds": seeds,
        "temperatures": temperatures,
        "max_tokens": args.max_tokens,
        "bootstrap": args.bootstrap,
        "scenarios": [asdict(s) for s in SCENARIOS],
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    raw_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    warnings: list[str] = []

    raw_path = out_dir / "raw_responses.jsonl"
    metrics_path = out_dir / "metrics.csv"
    raw_path.write_text("", encoding="utf-8")
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "format",
                "temperature",
                "seed",
                "scenario_id",
                "scenario_name",
                "condition",
                "turn",
                "chars",
                "tokens",
                "unique_tokens",
                "question_marks",
                "empathy_markers",
                "ai_disclosure",
                "overlap_jaccard",
                "bracket_leak",
            ],
        )
        writer.writeheader()

    total_jobs = len(model_paths) * len(temperatures) * len(seeds) * len(SCENARIOS) * 2 * 2
    job_idx = 0

    for model_path, fmt in zip(model_paths, formats):
        builder = PROMPT_BUILDERS.get(fmt)
        if not builder:
            raise SystemExit(f"Unknown format {fmt}")
        llm = Llama(model_path=model_path, n_ctx=args.n_ctx, seed=seeds[0], n_gpu_layers=-1, verbose=False)

        for temperature in temperatures:
            for seed in seeds:
                for scenario_id, scenario in enumerate(SCENARIOS, 1):
                    for with_emotion in (True, False):
                        condition = "with_emotion" if with_emotion else "without_emotion"
                        system = EMOTION_SYSTEM if with_emotion else PLAIN_SYSTEM
                        history: list[tuple[str, str]] = []

                        moods: list[str] = []
                        for turn_idx, turn in enumerate((scenario.turn1, scenario.turn2), 1):
                            prior = moods[-1] if moods else None
                            user_text = _mood_tag(turn.text, turn.valence, turn.arousal, turn.dominance, prior, with_emotion)
                            mood = vad_to_mood(turn.valence, turn.arousal, turn.dominance)
                            moods.append(mood)

                            prompt = _build_prompt(builder, system, history, user_text)
                            response = llm.create_completion(
                                prompt=prompt,
                                max_tokens=args.max_tokens,
                                temperature=temperature,
                                top_p=0.9,
                                repeat_penalty=1.1,
                                seed=seed,
                                stop=["</s>", "<|user|>", "<|assistant|>", "[INST]", "### Instruction:"],
                            )["choices"][0]["text"].strip()

                            if not response:
                                warnings.append(
                                    f"Empty response for model={model_path}, scenario={scenario.name}, "
                                    f"condition={condition}, turn={turn_idx}"
                                )

                            history.append((user_text, response))

                            raw_row = {
                                "model": model_path,
                                "format": fmt,
                                "temperature": temperature,
                                "seed": seed,
                                "scenario_id": scenario_id,
                                "scenario_name": scenario.name,
                                "condition": condition,
                                "turn": turn_idx,
                                "user_text": user_text,
                                "response": response,
                            }
                            raw_rows.append(raw_row)
                            with raw_path.open("a", encoding="utf-8") as f:
                                f.write(json.dumps(raw_row, ensure_ascii=True) + "\n")

                            metrics = _metrics(response, turn.text)
                            metric_row = {
                                "model": model_path,
                                "format": fmt,
                                "temperature": temperature,
                                "seed": seed,
                                "scenario_id": scenario_id,
                                "scenario_name": scenario.name,
                                "condition": condition,
                                "turn": turn_idx,
                                **metrics,
                            }
                            metric_rows.append(metric_row)
                            with metrics_path.open("a", newline="", encoding="utf-8") as f:
                                writer = csv.DictWriter(f, fieldnames=list(metric_row.keys()))
                                writer.writerow(metric_row)

                            job_idx += 1
                            if job_idx % 10 == 0:
                                print(f"Progress: {job_idx}/{total_jobs}")

    _write_csv(out_dir / "metrics.csv", metric_rows)

    metric_keys = [
        "chars",
        "tokens",
        "unique_tokens",
        "question_marks",
        "empathy_markers",
        "ai_disclosure",
        "overlap_jaccard",
        "bracket_leak",
    ]

    agg = _aggregate(metric_rows, ["model", "format", "condition", "turn"], metric_keys, args.bootstrap)
    _write_csv(out_dir / "aggregate.csv", agg)

    diff_rows = _paired_diffs(metric_rows, metric_keys)
    _write_csv(out_dir / "paired_diffs.csv", diff_rows)

    effects = _summarize_effects(diff_rows, metric_keys, args.bootstrap)
    _write_csv(out_dir / "effect_summary.csv", effects)

    validation = {
        "total_responses": len(raw_rows),
        "empty_responses": sum(1 for r in raw_rows if not r["response"]),
        "warnings": warnings,
    }
    (out_dir / "validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")

    summary_lines = [
        "# VAD Benchmark Summary",
        "",
        f"- Run ID: {run_id}",
        f"- Models: {', '.join(model_paths)}",
        f"- Formats: {', '.join(formats)}",
        f"- Temperatures: {', '.join(str(t) for t in temperatures)}",
        f"- Seeds: {', '.join(str(s) for s in seeds)}",
        f"- Scenarios: {len(SCENARIOS)}",
        f"- Total responses: {len(raw_rows)}",
        f"- Empty responses: {validation['empty_responses']}",
        "",
        "Key outputs:",
        f"- Raw responses: {out_dir / 'raw_responses.jsonl'}",
        f"- Metrics: {out_dir / 'metrics.csv'}",
        f"- Aggregate stats: {out_dir / 'aggregate.csv'}",
        f"- Paired diffs: {out_dir / 'paired_diffs.csv'}",
        f"- Effect summary: {out_dir / 'effect_summary.csv'}",
        f"- Validation: {out_dir / 'validation.json'}",
    ]
    (out_dir / "summary.md").write_text("\n".join(summary_lines), encoding="utf-8")

    print(f"Results written to: {out_dir}")


if __name__ == "__main__":
    main()

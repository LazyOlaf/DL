#!/usr/bin/env python3
"""LoRA fine-tuning for audio-to-VAD regression on IEMOCAP."""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoFeatureExtractor, AutoModel


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def _find_target_modules(model) -> list[str]:
    names = set()
    for name, _ in model.named_modules():
        if name.endswith(("q_proj", "k_proj", "v_proj", "query", "key", "value")):
            names.add(name.split(".")[-1])
    if not names:
        return ["q_proj", "k_proj", "v_proj"]
    return sorted(names)


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA fine-tune audio VAD model")
    parser.add_argument("--data", default="runs/iemocap_audio_vad.jsonl")
    parser.add_argument("--model", default="superb/wav2vec2-base-superb-er")
    parser.add_argument("--output", default="")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--skip-train-samples", type=int, default=0)
    parser.add_argument("--max-eval-samples", type=int, default=0)
    parser.add_argument("--train-sessions", default="Session1,Session2,Session3")
    parser.add_argument("--val-sessions", default="Session4")
    parser.add_argument("--test-sessions", default="Session5")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--amp", action="store_true", help="Enable mixed precision on CUDA")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    data_path = Path(args.data)
    rows = _load_jsonl(data_path)

    train_sessions = {s.strip() for s in args.train_sessions.split(",") if s.strip()}
    val_sessions = {s.strip() for s in args.val_sessions.split(",") if s.strip()}
    test_sessions = {s.strip() for s in args.test_sessions.split(",") if s.strip()}
    train_rows = [r for r in rows if r.get("session") in train_sessions]
    eval_rows = [r for r in rows if r.get("session") in val_sessions]
    test_rows = [r for r in rows if r.get("session") in test_sessions]
    if args.skip_train_samples > 0 and len(train_rows) > args.skip_train_samples:
        train_rows = train_rows[args.skip_train_samples :]
    if args.max_train_samples > 0:
        train_rows = train_rows[: args.max_train_samples]
    if args.max_eval_samples > 0:
        eval_rows = eval_rows[: args.max_eval_samples]

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output) if args.output else Path("runs") / f"audio_vad_lora_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    config = AutoConfig.from_pretrained(args.model)
    feature_extractor = AutoFeatureExtractor.from_pretrained(args.model)
    base_model = AutoModel.from_pretrained(args.model, config=config)

    target_modules = _find_target_modules(base_model)
    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=target_modules,
    )
    base_model.enable_input_require_grads = lambda: None
    base_model = get_peft_model(base_model, lora_cfg)

    hidden_size = getattr(config, "hidden_size", 768)
    head = torch.nn.Linear(hidden_size, 3)

    def to_dataset(rows):
        return Dataset.from_list(rows)

    train_ds = to_dataset(train_rows)
    eval_ds = to_dataset(eval_rows)

    def collate(batch):
        audio = []
        labels = []
        for item in batch:
            wav, sr = sf.read(item["wav_path"], dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav[:, 0]
            audio.append(wav)
            labels.append([item["valence"], item["arousal"], item["dominance"]])
        inputs = feature_extractor(audio, sampling_rate=16000, return_tensors="pt", padding=True)
        if "input_ids" in inputs:
            if "input_values" not in inputs:
                inputs["input_values"] = inputs["input_ids"]
            inputs.pop("input_ids", None)
        inputs["labels"] = torch.tensor(labels, dtype=torch.float32)
        return inputs

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    eval_loader = DataLoader(eval_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if args.grad_checkpointing and hasattr(base_model, "gradient_checkpointing_enable"):
        base_model.gradient_checkpointing_enable()
    base_model.to(device)
    head.to(device)
    base_model.train()
    head.train()

    optimizer = torch.optim.AdamW(list(base_model.parameters()) + list(head.parameters()), lr=args.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=(args.amp and device == "cuda"))

    losses = []
    for epoch in range(args.epochs):
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            if "input_ids" in batch:
                if "input_values" not in batch:
                    batch["input_values"] = batch["input_ids"]
                batch.pop("input_ids", None)
            labels = batch.pop("labels")
            with torch.cuda.amp.autocast(enabled=(args.amp and device == "cuda")):
                outputs = base_model.base_model.model(**batch)
                hidden = outputs.last_hidden_state.mean(dim=1)
                preds = head(hidden)
                loss = torch.nn.functional.mse_loss(preds, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            losses.append(loss.item())
        avg_loss = float(np.mean(losses)) if losses else float("nan")
        print(f"Epoch {epoch + 1}: loss={avg_loss:.4f}")

    # quick eval
    base_model.eval()
    head.eval()
    eval_losses = []
    with torch.no_grad():
        for batch in eval_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            if "input_ids" in batch:
                if "input_values" not in batch:
                    batch["input_values"] = batch["input_ids"]
                batch.pop("input_ids", None)
            labels = batch.pop("labels")
            with torch.cuda.amp.autocast(enabled=(args.amp and device == "cuda")):
                outputs = base_model.base_model.model(**batch)
                hidden = outputs.last_hidden_state.mean(dim=1)
                preds = head(hidden)
                eval_losses.append(torch.nn.functional.mse_loss(preds, labels).item())
    eval_loss = float(np.mean(eval_losses)) if eval_losses else float("nan")
    print(f"Eval loss: {eval_loss:.4f}")

    base_model.save_pretrained(out_dir / "adapter")
    feature_extractor.save_pretrained(out_dir / "adapter")
    torch.save(head.state_dict(), out_dir / "head.pt")
    info = dict(vars(args))
    info.update(
        {
            "train_samples": len(train_rows),
            "val_samples": len(eval_rows),
            "test_samples": len(test_rows),
            "val_loss": eval_loss,
        }
    )
    (out_dir / "config.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    print(f"Saved LoRA adapter to {out_dir / 'adapter'}")


if __name__ == "__main__":
    main()

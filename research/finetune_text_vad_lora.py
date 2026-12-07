#!/usr/bin/env python3
"""LoRA fine-tuning for text-to-VAD regression on IEMOCAP."""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA fine-tune text VAD model")
    parser.add_argument("--data", default="runs/iemocap_text_vad.jsonl")
    parser.add_argument("--model", default="j-hartmann/emotion-english-distilroberta-base")
    parser.add_argument("--output", default="")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--train-sessions", default="Session1,Session2,Session3")
    parser.add_argument("--val-sessions", default="Session4")
    parser.add_argument("--test-sessions", default="Session5")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    data_path = Path(args.data)
    rows = _load_jsonl(data_path)
    train_sessions = {s.strip() for s in args.train_sessions.split(",") if s.strip()}
    val_sessions = {s.strip() for s in args.val_sessions.split(",") if s.strip()}
    test_sessions = {s.strip() for s in args.test_sessions.split(",") if s.strip()}
    train_rows = [r for r in rows if r.get("session") in train_sessions]
    val_rows = [r for r in rows if r.get("session") in val_sessions]
    test_rows = [r for r in rows if r.get("session") in test_sessions]
    if args.max_train_samples > 0:
        train_rows = train_rows[: args.max_train_samples]

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output) if args.output else Path("runs") / f"text_vad_lora_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    config = AutoConfig.from_pretrained(args.model)
    config.num_labels = 3
    config.problem_type = "regression"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, config=config, ignore_mismatched_sizes=True
    )

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["query", "key", "value"],
    )
    model = get_peft_model(model, lora_cfg)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=args.max_length)

    dataset = Dataset.from_list(train_rows).map(tokenize, batched=True)
    dataset = dataset.remove_columns([c for c in dataset.column_names if c not in {"input_ids", "attention_mask", "valence", "arousal", "dominance"}])
    dataset.set_format(type="torch")

    def collate(batch):
        features = [{"input_ids": b["input_ids"], "attention_mask": b["attention_mask"]} for b in batch]
        padded = tokenizer.pad(features, return_tensors="pt")
        labels = torch.stack(
            [
                torch.tensor([item["valence"], item["arousal"], item["dominance"]], dtype=torch.float32)
                for item in batch
            ]
        )
        padded["labels"] = labels
        return padded

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    losses = []
    for epoch in range(args.epochs):
        for step, batch in enumerate(loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            losses.append(loss.item())
        avg_loss = float(np.mean(losses)) if losses else float("nan")
        print(f"Epoch {epoch + 1}: loss={avg_loss:.4f}")

    # quick val loss
    model.eval()
    val_loss = None
    if val_rows:
        val_ds = Dataset.from_list(val_rows).map(tokenize, batched=True)
        val_ds = val_ds.remove_columns([c for c in val_ds.column_names if c not in {"input_ids", "attention_mask", "valence", "arousal", "dominance"}])
        val_ds.set_format(type="torch")
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)
                val_losses.append(outputs.loss.item())
        val_loss = float(np.mean(val_losses)) if val_losses else None

    model.save_pretrained(out_dir / "adapter")
    tokenizer.save_pretrained(out_dir / "adapter")
    info = dict(vars(args))
    info.update(
        {
            "train_samples": len(train_rows),
            "val_samples": len(val_rows),
            "test_samples": len(test_rows),
            "val_loss": val_loss,
        }
    )
    (out_dir / "config.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    print(f"Saved LoRA adapter to {out_dir / 'adapter'}")


if __name__ == "__main__":
    main()

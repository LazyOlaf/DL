#!/usr/bin/env python3
"""Build an audio VAD dataset from IEMOCAP wav files + EmoEvaluation."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


LINE_RE = re.compile(
    r"^\[(?P<start>[\d.]+)\s+-\s+(?P<end>[\d.]+)\]\s+"
    r"(?P<utt>\S+)\s+(?P<label>\S+)\s+\[(?P<vad>[\d.,\s]+)\]"
)


def _scale_1_5(x: float) -> float:
    return max(0.0, min(1.0, (x - 1.0) / 4.0))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build IEMOCAP audio VAD dataset")
    parser.add_argument("--root", default="IEMOCAP_full_release")
    parser.add_argument("--out", default="runs/iemocap_audio_vad.jsonl")
    args = parser.parse_args()

    root = Path(args.root)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for eval_path in root.glob("Session*/dialog/EmoEvaluation/*.txt"):
        session = eval_path.parents[2].name
        with eval_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line.startswith("["):
                    continue
                m = LINE_RE.match(line)
                if not m:
                    continue
                utt = m.group("utt")
                vad_raw = m.group("vad")
                parts = [p.strip() for p in vad_raw.split(",")]
                if len(parts) != 3:
                    continue
                try:
                    v1, a1, d1 = (float(parts[0]), float(parts[1]), float(parts[2]))
                except ValueError:
                    continue
                dialog = "_".join(utt.split("_")[:-1])
                wav_path = root / session / "sentences" / "wav" / dialog / f"{utt}.wav"
                if not wav_path.exists():
                    continue
                rows.append(
                    {
                        "utt": utt,
                        "session": session,
                        "wav_path": str(wav_path),
                        "valence": _scale_1_5(v1),
                        "arousal": _scale_1_5(a1),
                        "dominance": _scale_1_5(d1),
                    }
                )

    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")

    print(f"Wrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()

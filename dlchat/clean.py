"""Response cleanup helpers."""
from __future__ import annotations

import re


_VAD_LINE_RE = re.compile(
    r"\bVAD\b|\bValence\b|\bArousal\b|\bDominance\b|"
    r"\bLow\s+[VAD]\b|\bHigh\s+[VAD]\b|"
    r"\bV\s*=\s*[-\d.]+\b.*\bA\s*=\s*[-\d.]+\b.*\bD\s*=\s*[-\d.]+\b",
    re.IGNORECASE,
)


def strip_vad_mentions(text: str) -> str:
    """Remove leaked VAD context from model responses."""
    if not text:
        return text
    text = re.sub(r"\[VAD:[^\]]+\]", "", text, flags=re.IGNORECASE)
    lines = []
    for line in text.splitlines():
        if _VAD_LINE_RE.search(line):
            continue
        lines.append(line)
    cleaned = " ".join(part.strip() for part in lines if part.strip())
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned

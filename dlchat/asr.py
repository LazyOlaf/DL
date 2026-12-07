"""Speech recognition via faster-whisper."""
from __future__ import annotations

import numpy as np
from faster_whisper import WhisperModel


class ASR:
    """Wrapper for faster-whisper ASR."""

    def __init__(self, *, model: str, device: str = "auto", compute_type: str = "auto") -> None:
        self._model = WhisperModel(model, device=device, compute_type=compute_type)

    def transcribe(self, audio_f32: np.ndarray, *, sample_rate: int) -> str:
        segments, _ = self._model.transcribe(audio_f32, language="en", vad_filter=False)
        return " ".join(s.text.strip() for s in segments).strip()

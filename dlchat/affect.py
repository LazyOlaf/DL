"""Emotion detection via pretrained audio models mapped to VAD."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from transformers import (
    AutoConfig,
    AutoFeatureExtractor,
    AutoModelForAudioClassification,
    AutoProcessor,
    Wav2Vec2Processor,
)
from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model, Wav2Vec2PreTrainedModel


@dataclass(frozen=True)
class VAD:
    """Valence-Arousal-Dominance prediction (0-1 scale)."""
    valence: float
    arousal: float
    dominance: float


_AUDIO_LABEL_VAD: dict[str, VAD] = {
    "angry": VAD(0.10, 0.85, 0.70),
    "anger": VAD(0.10, 0.85, 0.70),
    "disgust": VAD(0.10, 0.60, 0.45),
    "fear": VAD(0.10, 0.90, 0.20),
    "happy": VAD(0.90, 0.75, 0.75),
    "joy": VAD(0.90, 0.75, 0.75),
    "neutral": VAD(0.50, 0.50, 0.50),
    "sad": VAD(0.10, 0.30, 0.20),
    "sadness": VAD(0.10, 0.30, 0.20),
    "surprise": VAD(0.65, 0.85, 0.50),
    "calm": VAD(0.60, 0.35, 0.55),
    "excited": VAD(0.80, 0.85, 0.70),
}


class _RegressionHead(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.final_dropout)
        self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.dropout(features)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        return self.out_proj(x)


class _AudeeringEmotionModel(Wav2Vec2PreTrainedModel):
    def __init__(self, config) -> None:
        super().__init__(config)
        self.wav2vec2 = Wav2Vec2Model(config)
        self.classifier = _RegressionHead(config)
        self.init_weights()

    def forward(self, input_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.wav2vec2(input_values)
        hidden_states = outputs[0]
        pooled = torch.mean(hidden_states, dim=1)
        logits = self.classifier(pooled)
        return pooled, logits


@dataclass(frozen=True)
class AffectModel:
    """Wrapper for audio emotion models mapped to VAD."""
    model_id: str
    device: str = "auto"

    def __post_init__(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device != "auto":
            device = self.device
        object.__setattr__(self, "_device", device)

        if self.model_id.startswith("audeering/"):
            object.__setattr__(self, "_backend", "audeering")
            object.__setattr__(self, "_processor", Wav2Vec2Processor.from_pretrained(self.model_id))
            model = _AudeeringEmotionModel.from_pretrained(self.model_id).to(device)
            model.eval()
            object.__setattr__(self, "_model", model)
            object.__setattr__(self, "_config", None)
        else:
            object.__setattr__(self, "_backend", "hf_audio")
            try:
                processor = AutoProcessor.from_pretrained(self.model_id)
            except Exception:
                # Some audio models ship without a tokenizer; use feature extractor instead.
                processor = AutoFeatureExtractor.from_pretrained(self.model_id)
            config = AutoConfig.from_pretrained(self.model_id)
            model = AutoModelForAudioClassification.from_pretrained(self.model_id, config=config).to(device)
            model.eval()
            object.__setattr__(self, "_processor", processor)
            object.__setattr__(self, "_model", model)
            object.__setattr__(self, "_config", config)

    @torch.inference_mode()
    def predict(self, audio_f32: np.ndarray, *, sample_rate: int) -> VAD:
        if self._backend == "audeering":
            processed = self._processor(audio_f32, sampling_rate=sample_rate)
            x = processed["input_values"][0].reshape(1, -1)
            x = torch.from_numpy(x).to(self._device)

            _, logits = self._model(x)
            y = logits[0].detach().cpu().numpy()

            # Model outputs in approx 0..1, order is arousal/dominance/valence
            return VAD(
                valence=float(np.clip(y[2], 0.0, 1.0)),
                arousal=float(np.clip(y[0], 0.0, 1.0)),
                dominance=float(np.clip(y[1], 0.0, 1.0)),
            )

        processed = self._processor(audio_f32, sampling_rate=sample_rate, return_tensors="pt")
        inputs = None
        if "input_values" in processed:
            inputs = processed["input_values"]
        elif "input_features" in processed:
            inputs = processed["input_features"]
        if inputs is None:
            raise RuntimeError("Audio processor did not return input values")
        inputs = inputs.to(self._device)
        logits = self._model(inputs).logits
        config = self._config
        problem_type = getattr(config, "problem_type", None)
        num_labels = getattr(config, "num_labels", None)

        if problem_type == "regression" and num_labels == 3:
            raw = logits.squeeze(0).detach().cpu().numpy()
            return VAD(
                valence=float(_clip01(raw[0])),
                arousal=float(_clip01(raw[1])),
                dominance=float(_clip01(raw[2])),
            )

        probs = torch.softmax(logits, dim=-1).squeeze(0).detach().cpu().numpy()
        id2label = getattr(self._model.config, "id2label", {}) or {}

        total = 0.0
        v = a = d = 0.0
        for idx, prob in enumerate(probs):
            label = str(id2label.get(idx, "")).lower().strip()
            if label in _AUDIO_LABEL_VAD:
                vad = _AUDIO_LABEL_VAD[label]
                v += prob * vad.valence
                a += prob * vad.arousal
                d += prob * vad.dominance
                total += prob

        if total == 0.0:
            return VAD(0.50, 0.50, 0.50)

        return VAD(v / total, a / total, d / total)


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, value))

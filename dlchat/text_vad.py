"""Text-to-VAD inference using pretrained emotion classifiers or regressors."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from dlchat.affect import VAD


# Approximate VAD values for basic emotions (0..1 scale).
_LABEL_VAD: dict[str, VAD] = {
    "anger": VAD(0.10, 0.85, 0.70),
    "disgust": VAD(0.10, 0.60, 0.45),
    "fear": VAD(0.10, 0.90, 0.20),
    "joy": VAD(0.90, 0.75, 0.75),
    "love": VAD(0.85, 0.65, 0.70),
    "neutral": VAD(0.50, 0.50, 0.50),
    "optimism": VAD(0.80, 0.65, 0.70),
    "pessimism": VAD(0.20, 0.45, 0.30),
    "sadness": VAD(0.10, 0.30, 0.20),
    "surprise": VAD(0.65, 0.85, 0.50),
}


# Additional pretrained text emotion models commonly used for VAD mapping.
PRETRAINED_TEXT_VAD_MODELS: dict[str, str] = {
    "deberta_emobank_vad": "BenRongey/deberta-v3-base-emobank-vad",
    "distilroberta_emotion": "j-hartmann/emotion-english-distilroberta-base",
    "distilbert_emotion": "bhadresh-savani/distilbert-base-uncased-emotion",
    "bert_emotion": "nateraw/bert-base-uncased-emotion",
    "twitter_roberta_emotion": "cardiffnlp/twitter-roberta-base-emotion",
}


def _device_from_str(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


@dataclass(frozen=True)
class TextVADModel:
    """Map emotion classifier outputs to VAD via a label lookup."""
    model_id: str
    device: str = "cpu"
    scale: str = "auto"

    def __post_init__(self) -> None:
        resolved = _device_from_str(self.device)
        config = AutoConfig.from_pretrained(self.model_id)
        tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        model = AutoModelForSequenceClassification.from_pretrained(self.model_id, config=config).to(resolved)
        model.eval()
        object.__setattr__(self, "_config", config)
        object.__setattr__(self, "_device", resolved)
        object.__setattr__(self, "_tokenizer", tokenizer)
        object.__setattr__(self, "_model", model)

    @torch.inference_mode()
    def predict(self, text: str) -> VAD:
        if not text.strip():
            return VAD(0.50, 0.50, 0.50)

        tok = self._tokenizer(text, return_tensors="pt", truncation=True)
        tok = {k: v.to(self._device) for k, v in tok.items()}
        logits = self._model(**tok).logits
        config = self._config
        problem_type = getattr(config, "problem_type", None)
        num_labels = getattr(config, "num_labels", None)

        if problem_type == "regression" and num_labels == 3:
            raw = logits.squeeze(0).detach().cpu().numpy()
            v, a, d = float(raw[0]), float(raw[1]), float(raw[2])
            return _scale_vad(v, a, d, self.scale, self.model_id)

        probs = torch.softmax(logits, dim=-1).squeeze(0).detach().cpu().numpy()
        id2label = getattr(self._model.config, "id2label", {}) or {}

        total = 0.0
        v = a = d = 0.0
        for idx, prob in enumerate(probs):
            label = str(id2label.get(idx, "")).lower().strip()
            if label in _LABEL_VAD:
                vad = _LABEL_VAD[label]
                v += prob * vad.valence
                a += prob * vad.arousal
                d += prob * vad.dominance
                total += prob

        if total == 0.0:
            return VAD(0.50, 0.50, 0.50)

        return VAD(v / total, a / total, d / total)


def _scale_vad(valence: float, arousal: float, dominance: float, scale: str, model_id: str) -> VAD:
    if scale == "none":
        return VAD(_clip01(valence), _clip01(arousal), _clip01(dominance))

    if scale == "emobank_1_5":
        return VAD(_clip01((valence - 1.0) / 4.0), _clip01((arousal - 1.0) / 4.0), _clip01((dominance - 1.0) / 4.0))

    # auto: detect out-of-range regression outputs
    if "emobank" in model_id.lower() or max(valence, arousal, dominance) > 1.2 or min(valence, arousal, dominance) < -0.2:
        return VAD(_clip01((valence - 1.0) / 4.0), _clip01((arousal - 1.0) / 4.0), _clip01((dominance - 1.0) / 4.0))

    return VAD(_clip01(valence), _clip01(arousal), _clip01(dominance))


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, value))

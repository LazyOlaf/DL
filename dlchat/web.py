"""Minimal web UI backend for DLChat."""
from __future__ import annotations

import os
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np
from flask import Flask, jsonify, request, send_file
from imageio_ffmpeg import get_ffmpeg_exe

from dlchat.affect import AffectModel, VAD
from dlchat.clean import strip_vad_mentions
from dlchat.llm import LLM, LLMConfig, build_llama3_prompt, build_phi2_prompt, build_prompt, build_tinyllama_prompt
from dlchat.prompts import EMOTION_SYSTEM_PROMPT, format_vad_context

app = Flask(__name__)

_ASR_MODEL = os.getenv("DLCHAT_ASR_MODEL", "small.en")
_LLM_GGUF = os.getenv("DLCHAT_LLM_GGUF", "models/phi2.gguf")
_LLM_FORMAT = os.getenv("DLCHAT_LLM_FORMAT", "phi2")
_LLM_N_CTX = int(os.getenv("DLCHAT_LLM_N_CTX", "2048"))
_LLM_N_GPU_LAYERS = int(os.getenv("DLCHAT_LLM_N_GPU_LAYERS", "0"))
_AFFECT_MODEL = os.getenv("DLCHAT_AFFECT_MODEL", "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim")

_WEB_SYSTEM_PROMPT = (
    EMOTION_SYSTEM_PROMPT
    + "\n\nConstraints: Do not mention being an AI, a model, or instructions. "
    + "Do not repeat yourself or the user's words. Keep responses conversational and grounded. "
    + "Avoid cheerleading or saying you're glad; do not imply the user feels positive when they do not. "
    + "Respond in 3-5 sentences."
)

_llm = LLM(model_path=_LLM_GGUF, n_ctx=_LLM_N_CTX, seed=42, n_gpu_layers=_LLM_N_GPU_LAYERS)
_affect = AffectModel(model_id=_AFFECT_MODEL)

_histories: dict[str, list[tuple[str, str]]] = {}
_turn_index: dict[str, int] = {}
_fixed_audio: list[str] = [
    str(Path(__file__).resolve().parents[1] / "runs" / "20260119_095312" / "audio" / "000017.wav"),
    str(Path(__file__).resolve().parents[1] / "runs" / "20260119_095312" / "audio" / "1.mp3"),
]


def _load_wav_16k_mono(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        pcm = wf.readframes(wf.getnframes())

    if sampwidth != 2:
        raise RuntimeError("Expected 16-bit PCM wav")

    audio_i16 = np.frombuffer(pcm, dtype=np.int16)
    if n_channels > 1:
        audio_i16 = audio_i16.reshape(-1, n_channels)[:, 0]

    return audio_i16.astype(np.float32) / 32768.0, sr


def _convert_to_wav(src_path: str) -> str:
    ffmpeg = get_ffmpeg_exe()
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    tmp.close()
    os.system(f"\"{ffmpeg}\" -y -i \"{src_path}\" -ar 16000 -ac 1 \"{tmp.name}\" >/dev/null 2>&1")
    return tmp.name


def _prompt_builder():
    if _LLM_FORMAT == "mistral":
        return build_prompt
    if _LLM_FORMAT == "tinyllama":
        return build_tinyllama_prompt
    if _LLM_FORMAT == "phi2":
        return build_phi2_prompt
    if _LLM_FORMAT == "llama3":
        return build_llama3_prompt
    raise ValueError(f"Unknown LLM format: {_LLM_FORMAT}")


def _clean_response(text: str, user_text: str) -> str:
    cleaned = text.replace("<|endofgeneration|>", "").replace("<|endoftext|>", "")
    cleaned = strip_vad_mentions(cleaned)
    for marker in ("### Instruction:", "### Response:", "Instruct:", "Output:", "# IDEAS", "## IDEAS", "IDEAS:"):
        if marker in cleaned:
            cleaned = cleaned.split(marker, 1)[0]
    lines = [line for line in cleaned.splitlines() if not line.strip().startswith("[VAD")]
    cleaned = " ".join(line.strip() for line in lines if line.strip())

    # Strip bracketed numeric artifacts like [0. 38] or [0.23].
    import re
    cleaned = re.sub(r"\[[0-9.\s:-]+\]", "", cleaned)
    cleaned = re.sub(r"\b\d+\]", "", cleaned)
    cleaned = re.sub(r"\s*-\s*", " ", cleaned)

    if user_text:
        cleaned = re.sub(re.escape(user_text), "", cleaned, flags=re.IGNORECASE)

    # Deduplicate and filter near-duplicates.
    parts: list[str] = []
    seen = set()
    seen_tokens: list[set[str]] = []
    for chunk in cleaned.replace("!", ".").replace("?", ".").split("."):
        sent = chunk.strip()
        if not sent:
            continue
        key = sent.lower()
        if key in seen:
            continue
        tokens = {t for t in key.split() if t}
        if any(len(tokens & prev) / max(1, len(tokens | prev)) > 0.8 for prev in seen_tokens):
            continue
        seen.add(key)
        seen_tokens.append(tokens)
        parts.append(sent)

    parts = parts[:4]
    cleaned = ". ".join(parts).strip()
    if cleaned:
        cleaned += "."
    if not cleaned:
        return "I hear you. That sounds heavy, and you don’t have to carry it alone."
    return cleaned


def _fallback_response(vad: dict | None) -> str:
    if not vad:
        return (
            "I'm really sorry it feels this heavy. You're not alone in this, and I'm here with you. "
            "We can take it one step at a time—what feels like the hardest part right now?"
        )
    v = vad.get("valence", 0.5)
    a = vad.get("arousal", 0.5)
    d = vad.get("dominance", 0.5)
    pv = vad.get("prev_valence", v)
    pa = vad.get("prev_arousal", a)
    pd = vad.get("prev_dominance", d)

    if v < 0.4 and a < 0.4:
        return (
            "I understand. We can take this one step at a time together. "
            "What would feel like a small, manageable next step?"
        )
    if v < 0.4 and a > 0.6:
        return (
            "I'm sorry you're feeling so overwhelmed. You're not alone in this, and I'm here to help. "
            "Would it help to talk through what's making it feel like too much?"
        )
    if v > 0.6 and a > 0.6:
        return (
            "I can hear the energy there. If you want, we can channel it into one clear next step. "
            "What feels most important to tackle first?"
        )
    if v > 0.6 and a < 0.4:
        return (
            "That sounds steady and calm. If you want, we can gently sort through what’s on your mind. "
            "Where would you like to start?"
        )

    if v < pv and a < pa and d < pd:
        return (
            "I understand. We can take this one step at a time together. "
            "What would feel like the smallest next step?"
        )
    return (
        "I'm here with you. We can take this one step at a time. "
        "What’s the hardest part right now?"
    )


@app.get("/")
def index() -> Any:
    root = Path(__file__).resolve().parents[1]
    return send_file(root / "ui" / "index.html")


@app.post("/api/transcribe")
def transcribe() -> Any:
    data = request.form or {}
    session_id = data.get("session_id", "default")
    idx = _turn_index.get(session_id, 0)
    if idx >= len(_fixed_audio):
        return jsonify({"error": "no more audio"}), 400

    src_path = _fixed_audio[idx]
    _turn_index[session_id] = idx + 1

    if src_path.endswith(".wav"):
        audio_f32, sr = _load_wav_16k_mono(src_path)
    else:
        wav_path = _convert_to_wav(src_path)
        audio_f32, sr = _load_wav_16k_mono(wav_path)

    from faster_whisper import WhisperModel

    asr = WhisperModel(_ASR_MODEL, device="cpu", compute_type="int8")
    segments, _ = asr.transcribe(audio_f32, language="en", vad_filter=False)
    text = " ".join(s.text.strip() for s in segments).strip()

    vad = _affect.predict(audio_f32, sample_rate=sr)

    return jsonify(
        {
            "text": text,
            "vad": {"valence": vad.valence, "arousal": vad.arousal, "dominance": vad.dominance},
        }
    )


@app.post("/api/respond")
def respond() -> Any:
    data = request.get_json(force=True)
    session_id = data.get("session_id", "default")
    text = (data.get("text") or "").strip()
    vad = data.get("vad")

    if not text:
        return jsonify({"response": _fallback_response(vad), "warning": "missing text"})

    history = _histories.setdefault(session_id, [])
    prompt_builder = _prompt_builder()

    if vad:
        vad_ctx = format_vad_context(
            vad["valence"], vad["arousal"], vad["dominance"],
            vad.get("prev_valence"), vad.get("prev_arousal"), vad.get("prev_dominance"),
        )
        shift_note = ""
        if all(k in vad for k in ("prev_valence", "prev_arousal", "prev_dominance")):
            v_down = vad["valence"] < vad["prev_valence"]
            a_down = vad["arousal"] < vad["prev_arousal"]
            d_down = vad["dominance"] < vad["prev_dominance"]
            if v_down or a_down or d_down:
                parts = []
                if v_down:
                    parts.append("mood dipped more negative")
                if a_down:
                    parts.append("energy/activation dropped noticeably")
                if d_down:
                    parts.append("sense of control weakened")
                shift_note = "Emotional shift: " + "; ".join(parts)
        if shift_note:
            user_block = f"{vad_ctx}\n{shift_note}\n\n{text}"
        else:
            user_block = f"{vad_ctx}\n\n{text}"
    else:
        user_block = text

    prompt = prompt_builder(system_prompt=_WEB_SYSTEM_PROMPT, history=history, user_message=user_block)

    config = LLMConfig(
        seed=42,
        temperature=0.2,
        top_p=0.8,
        top_k=40,
        repeat_penalty=1.2,
        max_new_tokens=280,
    )
    response = _llm.complete(
        prompt,
        config=config,
        stop=[
            "</s>",
            "<s>",
            "[INST]",
            "<|eot_id|>",
            "<|endofgeneration|>",
            "<|endoftext|>",
            "# IDEAS",
            "## IDEAS",
            "IDEAS:",
        ],
    )
    response = _clean_response(response, text)
    banned = (
        "i'm glad",
        "i do feel",
        "you are right",
        "i am a conversational assistant",
        "i am an ai",
        "i'm here to support you",
        "i am here to help",
        "i'm here to help",
    )
    normalized = response.lower().replace("i'am", "i am").replace("’", "'")
    if any(b in normalized for b in banned):
        response = _fallback_response(vad)

    history.append((user_block, response))

    return jsonify({"response": response})


def main() -> None:
    app.run(host="0.0.0.0", port=5000, debug=False)


if __name__ == "__main__":
    main()

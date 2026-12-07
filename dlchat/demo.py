"""CLI demo using fixed audio files instead of microphone input."""
from __future__ import annotations

import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe

import json

from dlchat.affect import AffectModel, VAD
from dlchat.clean import strip_vad_mentions
from dlchat.llm import LLM, LLMConfig, build_llama3_prompt, build_phi2_prompt, build_prompt, build_tinyllama_prompt
from dlchat.prompts import EMOTION_SYSTEM_PROMPT, format_vad_context
from dlchat.text_vad import TextVADModel


def _load_wav_16k_mono(path: str) -> np.ndarray:
    with wave.open(path, "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        pcm = wf.readframes(wf.getnframes())

    if sampwidth != 2 or n_channels != 1 or sr != 16000:
        raise RuntimeError("Expected 16kHz mono 16-bit PCM wav")

    audio_i16 = np.frombuffer(pcm, dtype=np.int16)
    return (audio_i16.astype(np.float32) / 32768.0).copy()


def _convert_to_wav_16k_mono(src_path: str) -> str:
    ffmpeg = get_ffmpeg_exe()
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    tmp.close()
    subprocess.run(
        [ffmpeg, "-y", "-i", src_path, "-ar", "16000", "-ac", "1", tmp.name],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return tmp.name


def _load_audio_file(path: str) -> np.ndarray:
    if path.lower().endswith(".wav"):
        try:
            return _load_wav_16k_mono(path)
        except RuntimeError:
            wav_path = _convert_to_wav_16k_mono(path)
            return _load_wav_16k_mono(wav_path)

    wav_path = _convert_to_wav_16k_mono(path)
    return _load_wav_16k_mono(wav_path)


def _prompt_builder(llm_format: str):
    if llm_format == "mistral":
        return build_prompt
    if llm_format == "tinyllama":
        return build_tinyllama_prompt
    if llm_format == "phi2":
        return build_phi2_prompt
    if llm_format == "llama3":
        return build_llama3_prompt
    raise ValueError(f"Unknown LLM format: {llm_format}")


def _to_neg1_1(vad: VAD) -> VAD:
    return VAD(
        valence=vad.valence * 2 - 1,
        arousal=vad.arousal * 2 - 1,
        dominance=vad.dominance * 2 - 1,
    )


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _fuse_vad(
    *,
    audio_vad: VAD | None,
    text_vad: VAD | None,
    mode: str,
    weights_path: str | None,
) -> VAD | None:
    if audio_vad is None and text_vad is None:
        return None
    if mode == "audio" or text_vad is None:
        return audio_vad
    if mode == "text" or audio_vad is None:
        return text_vad
    if mode == "avg":
        return VAD(
            valence=(audio_vad.valence + text_vad.valence) / 2,
            arousal=(audio_vad.arousal + text_vad.arousal) / 2,
            dominance=(audio_vad.dominance + text_vad.dominance) / 2,
        )
    if mode == "weighted":
        w = 0.5
        if weights_path:
            try:
                data = json.loads(Path(weights_path).read_text(encoding="utf-8"))
                per_dim = data.get("weighted_best_per_dim")
                if per_dim and len(per_dim) == 3:
                    w = float(sum(per_dim)) / 3.0
            except (OSError, ValueError):
                pass
        return VAD(
            valence=w * audio_vad.valence + (1 - w) * text_vad.valence,
            arousal=w * audio_vad.arousal + (1 - w) * text_vad.arousal,
            dominance=w * audio_vad.dominance + (1 - w) * text_vad.dominance,
        )
    if mode == "linear_regression":
        if not weights_path:
            return audio_vad
        try:
            data = json.loads(Path(weights_path).read_text(encoding="utf-8"))
            weights = data.get("linear_regression_weights")
            if not weights or len(weights) != 3:
                return audio_vad
            vals = []
            for dim in range(3):
                w_audio, w_text, bias = weights[dim]
                audio_val = getattr(audio_vad, ("valence", "arousal", "dominance")[dim])
                text_val = getattr(text_vad, ("valence", "arousal", "dominance")[dim])
                pred = (w_audio * audio_val) + (w_text * text_val) + bias
                vals.append(_clip01(float(pred)))
            return VAD(vals[0], vals[1], vals[2])
        except (OSError, ValueError, TypeError):
            return audio_vad
    raise ValueError(f"Unknown fusion mode: {mode}")


def _fallback_response() -> str:
    return (
        "I'm here with you. We can take this one step at a time. "
        "What’s the hardest part right now?"
    )


def run_demo_audio_files(
    *,
    audio_files: list[str],
    llm_gguf_path: str,
    llm_format: str,
    asr_model: str,
    asr_device: str,
    asr_compute_type: str,
    affect_model_id: str,
    text_vad_model_id: str,
    text_vad_device: str,
    text_vad_scale: str,
    vad_fusion: str,
    vad_fusion_weights: str | None,
    n_ctx: int,
    seed: int,
    temperature: float,
    top_p: float,
    top_k: int,
    repeat_penalty: float,
    max_new_tokens: int,
    vad_range: str,
) -> None:
    from faster_whisper import WhisperModel

    llm = LLM(model_path=llm_gguf_path, n_ctx=n_ctx, seed=seed, n_gpu_layers=0)
    asr = WhisperModel(asr_model, device=asr_device, compute_type=asr_compute_type)
    affect = AffectModel(model_id=affect_model_id)
    text_vad = TextVADModel(model_id=text_vad_model_id, device=text_vad_device, scale=text_vad_scale)

    prompt_builder = _prompt_builder(llm_format)
    config = LLMConfig(
        seed=seed,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        repeat_penalty=repeat_penalty,
        max_new_tokens=max_new_tokens,
    )

    history: list[tuple[str, str]] = []
    prev_vad: VAD | None = None

    for audio_path in audio_files:
        print("listening...")
        audio_f32 = _load_audio_file(audio_path)

        segments, _ = asr.transcribe(audio_f32, language="en", vad_filter=False)
        asr_text = " ".join(s.text.strip() for s in segments).strip()

        audio_vad = affect.predict(audio_f32, sample_rate=16000)
        text_vad_pred = text_vad.predict(asr_text)
        fused_vad = _fuse_vad(
            audio_vad=audio_vad,
            text_vad=text_vad_pred,
            mode=vad_fusion,
            weights_path=vad_fusion_weights,
        )
        if fused_vad is None:
            fused_vad = audio_vad
        vad_for_prompt = _to_neg1_1(fused_vad) if vad_range == "neg1_1" else fused_vad

        vad_context = format_vad_context(
            vad_for_prompt.valence,
            vad_for_prompt.arousal,
            vad_for_prompt.dominance,
            prev_vad.valence if prev_vad else None,
            prev_vad.arousal if prev_vad else None,
            prev_vad.dominance if prev_vad else None,
        )
        user_block = f"{vad_context}\n\n{asr_text}" if asr_text else f"{vad_context}\n\n"

        prompt = prompt_builder(
            system_prompt=EMOTION_SYSTEM_PROMPT,
            history=history,
            user_message=user_block,
        )

        response = _fallback_response() if not asr_text else llm.complete(prompt, config=config)
        response = strip_vad_mentions(response) or _fallback_response()
        print(f"Assistant: {response}")

        history.append((user_block, response))
        prev_vad = vad_for_prompt

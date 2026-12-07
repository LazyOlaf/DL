"""CLI entrypoint for dlchat."""
import argparse

from dlchat.realtime import run_realtime


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dlchat")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("devices", help="List audio devices")
    demo = sub.add_parser("demo", help="Run two-turn demo with audio files")
    demo.add_argument("--audio-files", nargs="+", required=True, help="Audio files to process in order")
    demo.add_argument("--llm-gguf", default="models/mistral.gguf", help="Path to GGUF model")
    demo.add_argument("--llm-format", default="mistral", choices=["mistral", "tinyllama", "phi2", "llama3"])
    demo.add_argument("--asr-model", default="small.en", help="faster-whisper model")
    demo.add_argument("--asr-device", default="cpu", choices=["auto", "cpu", "cuda"])
    demo.add_argument("--asr-compute-type", default="int8", help="faster-whisper compute_type")
    demo.add_argument("--affect-model-id", default="audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim")
    demo.add_argument("--text-vad-model-id", default="j-hartmann/emotion-english-distilroberta-base")
    demo.add_argument("--text-vad-device", default="cpu", choices=["auto", "cpu", "cuda"])
    demo.add_argument("--text-vad-scale", default="auto", choices=["auto", "none", "emobank_1_5"])
    demo.add_argument("--vad-fusion", default="linear_regression", choices=["audio", "text", "avg", "weighted", "linear_regression"])
    demo.add_argument("--vad-fusion-weights", default="runs/vad_fusion_meta.json")
    demo.add_argument("--vad-range", default="0_1", choices=["0_1", "neg1_1"], help="Range for VAD in LLM prompt")
    demo.add_argument("--n-ctx", type=int, default=16384)
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--temperature", type=float, default=0.7)
    demo.add_argument("--top-p", type=float, default=0.9)
    demo.add_argument("--top-k", type=int, default=40)
    demo.add_argument("--repeat-penalty", type=float, default=1.10)
    demo.add_argument("--max-new-tokens", type=int, default=256)

    rt = sub.add_parser("realtime", help="Run realtime conversation")
    rt.add_argument("--llm-gguf", default="models/mistral.gguf", help="Path to GGUF model")
    rt.add_argument("--llm-format", default="mistral", choices=["mistral", "tinyllama", "phi2", "llama3"])
    rt.add_argument("--asr-model", default="small.en", help="faster-whisper model")
    rt.add_argument("--asr-device", default="cpu", choices=["auto", "cpu", "cuda"])
    rt.add_argument("--asr-compute-type", default="int8", help="faster-whisper compute_type")
    rt.add_argument("--affect-model-id", default="audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim")
    rt.add_argument("--text-vad", action="store_true", help="Enable text-based VAD")
    rt.add_argument("--text-vad-model-id", default="BenRongey/deberta-v3-base-emobank-vad")
    rt.add_argument("--text-vad-device", default="cpu", choices=["auto", "cpu", "cuda"])
    rt.add_argument("--text-vad-scale", default="auto", choices=["auto", "none", "emobank_1_5"])
    rt.add_argument("--vad-fusion", default="audio", choices=["audio", "text", "avg", "weighted"])
    rt.add_argument("--vad-audio-weight", type=float, default=0.6, help="Audio weight for weighted fusion (0..1)")
    rt.add_argument("--vad-range", default="0_1", choices=["0_1", "neg1_1"], help="Range for VAD in LLM prompt")
    rt.add_argument("--audio-device", type=int, default=None)
    rt.add_argument("--vad-mode", type=int, default=2, choices=[0, 1, 2, 3])
    rt.add_argument("--sample-rate", type=int, default=16000)
    rt.add_argument("--frame-ms", type=int, default=30, choices=[10, 20, 30])
    rt.add_argument("--silence-ms", type=int, default=900)
    rt.add_argument("--min-utterance-ms", type=int, default=250)
    rt.add_argument("--max-utterance-s", type=float, default=20.0)
    rt.add_argument("--n-ctx", type=int, default=16384)
    rt.add_argument("--seed", type=int, default=42)
    rt.add_argument("--temperature", type=float, default=0.7)
    rt.add_argument("--top-p", type=float, default=0.9)
    rt.add_argument("--top-k", type=int, default=40)
    rt.add_argument("--repeat-penalty", type=float, default=1.10)
    rt.add_argument("--max-new-tokens", type=int, default=256)
    rt.add_argument("--no-emotion", action="store_true", help="Disable emotion detection")
    rt.add_argument("--tts", action="store_true", help="Enable TTS output")

    args = parser.parse_args(argv)

    if args.cmd == "devices":
        import sounddevice as sd
        print(sd.query_devices())
        return 0

    if args.cmd == "realtime":
        run_realtime(
            llm_gguf_path=args.llm_gguf,
            llm_format=args.llm_format,
            asr_model=args.asr_model,
            asr_device=args.asr_device,
            asr_compute_type=args.asr_compute_type,
            affect_model_id=args.affect_model_id,
            text_vad_enabled=args.text_vad,
            text_vad_model_id=args.text_vad_model_id,
            text_vad_device=args.text_vad_device,
            text_vad_scale=args.text_vad_scale,
            vad_fusion=args.vad_fusion,
            vad_audio_weight=args.vad_audio_weight,
            vad_range=args.vad_range,
            audio_device=args.audio_device,
            vad_mode=args.vad_mode,
            sample_rate=args.sample_rate,
            frame_ms=args.frame_ms,
            silence_ms=args.silence_ms,
            min_utterance_ms=args.min_utterance_ms,
            max_utterance_s=args.max_utterance_s,
            n_ctx=args.n_ctx,
            seed=args.seed,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            repeat_penalty=args.repeat_penalty,
            max_new_tokens=args.max_new_tokens,
            emotion_enabled=not args.no_emotion,
            tts_enabled=args.tts,
        )
        return 0

    if args.cmd == "demo":
        from dlchat.demo import run_demo_audio_files

        run_demo_audio_files(
            audio_files=args.audio_files,
            llm_gguf_path=args.llm_gguf,
            llm_format=args.llm_format,
            asr_model=args.asr_model,
            asr_device=args.asr_device,
            asr_compute_type=args.asr_compute_type,
            affect_model_id=args.affect_model_id,
            text_vad_model_id=args.text_vad_model_id,
            text_vad_device=args.text_vad_device,
            text_vad_scale=args.text_vad_scale,
            vad_fusion=args.vad_fusion,
            vad_fusion_weights=args.vad_fusion_weights,
            n_ctx=args.n_ctx,
            seed=args.seed,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            repeat_penalty=args.repeat_penalty,
            max_new_tokens=args.max_new_tokens,
            vad_range=args.vad_range,
        )
        return 0

    raise RuntimeError("unreachable")


if __name__ == "__main__":
    raise SystemExit(main())

# DLChat

Real-time emotion-aware conversational assistant. Detects user emotion from speech (VAD: valence/arousal/dominance) and uses it to guide LLM responses.

## Quick Start

```bash
# Install system dependency
sudo apt install portaudio19-dev

# Create environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements_phase_a.txt

# Download a GGUF model
mkdir -p models
# Place your model at models/mistral.gguf

# Run
python -m dlchat realtime              # With emotion
python -m dlchat realtime --no-emotion # Without emotion
python -m dlchat realtime --tts        # With TTS
python -m dlchat realtime --llm-gguf models/phi2.gguf --llm-format phi2
python -m dlchat realtime --asr-device cpu --asr-compute-type int8
python -m dlchat realtime --text-vad --vad-fusion weighted --text-vad-model-id BenRongey/deberta-v3-base-emobank-vad --vad-range neg1_1
python -m dlchat realtime --llm-format llama3 --llm-gguf models/llama3-8b-instruct.gguf
python -m dlchat realtime --affect-model-id audeering/wav2vec2-base-robust-12-ft-emotion-msp-dim
python -m dlchat realtime --affect-model-id superb/wav2vec2-base-superb-er
python -m dlchat devices               # List audio devices

# Minimal Web UI

```bash
python -m dlchat.web
```

Open http://localhost:5000 to use the mic-driven UI. The UI only displays assistant responses; listening covers ASR+VAD, and thinking covers LLM generation.
```

## How It Works

1. Microphone input with WebRTC VAD for utterance detection
2. faster-whisper transcribes speech
3. audeering model predicts VAD (valence/arousal/dominance)
4. (Optional) text emotion model predicts VAD from the transcript
5. Local LLM responds conditioned on transcript + fused VAD
6. Optional TTS speaks the response

The LLM receives VAD as numeric context:
```
[VAD: V=0.30, A=0.75, D=0.25 | prev: V=0.50, A=0.40, D=0.50]

I lost my job yesterday...
```

## Project Structure

```
dlchat/
  cli.py       # CLI entrypoint
  realtime.py  # Conversation loop
  affect.py    # Emotion detection
  asr.py       # Speech recognition
  audio.py     # Mic + VAD segmentation
  llm.py       # LLM wrapper
  prompts.py   # System prompts
  logging.py   # Turn logging

## Pretrained VAD Models

Audio-to-VAD (pretrained, small options included):
- `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim` (regression, default)
- `audeering/wav2vec2-base-robust-12-ft-emotion-msp-dim` (smaller regression)
- `superb/wav2vec2-base-superb-er` (emotion labels mapped to VAD)
- `superb/hubert-base-superb-er` (emotion labels mapped to VAD)

Text-to-VAD (pretrained options):
- `BenRongey/deberta-v3-base-emobank-vad` (VAD regression)
- `j-hartmann/emotion-english-distilroberta-base`
- `bhadresh-savani/distilbert-base-uncased-emotion`
- `nateraw/bert-base-uncased-emotion`
- `cardiffnlp/twitter-roberta-base-emotion`
```

## Test Bench

`testbench_vad_conversations.py` tests emotion-aware vs plain responses across 9 scenarios.

## Logs

Each session logs to `runs/<timestamp>/`:
- `turns.jsonl`: Conversation with VAD, prompts, responses
- `audio/*.wav`: Utterance recordings

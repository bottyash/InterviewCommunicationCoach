"""
Cascaded voice I/O: speech-to-text via faster-whisper, text-to-speech via
Piper. Used for the "Voice (cascaded)" mode - turn-based, push-to-talk.

This keeps a clean text transcript at every step, which is what
analyze.py needs for scoring. That's the main reason this mode exists
alongside native speech-to-speech (see moshi_native.py): it plugs
directly into the same feedback pipeline as typed conversation.
"""

import subprocess
import tempfile
import wave
from pathlib import Path

from faster_whisper import WhisperModel

_whisper_model = None

# Path to a downloaded Piper voice model, e.g. en_US-lessac-medium.onnx
# Download from https://github.com/rhasspy/piper/releases (voices repo)
PIPER_VOICE_PATH = "voices/en_US-lessac-medium.onnx"


def get_whisper_model() -> WhisperModel:
    """Lazy-load so the model only loads once per Streamlit session, not per call."""
    global _whisper_model
    if _whisper_model is None:
        _whisper_model = WhisperModel("base", device="cpu", compute_type="int8")
    return _whisper_model


def transcribe_audio_bytes(audio_bytes: bytes) -> str:
    """Transcribe a recorded audio clip (wav bytes) to text."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    model = get_whisper_model()
    segments, _ = model.transcribe(tmp_path)
    text = " ".join(seg.text for seg in segments).strip()

    Path(tmp_path).unlink(missing_ok=True)
    return text


def synthesize_speech(text: str, voice_path: str = PIPER_VOICE_PATH) -> bytes:
    """
    Synthesize text to speech using Piper (local CLI binary + voice model).
    Returns raw wav bytes for st.audio() playback.

    Requires: piper installed and on PATH (pip install piper-tts, or the
    prebuilt binary from https://github.com/rhasspy/piper), and a voice
    .onnx model downloaded to PIPER_VOICE_PATH.
    """
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        out_path = tmp.name

    result = subprocess.run(
        ["piper", "--model", voice_path, "--output_file", out_path],
        input=text.encode("utf-8"),
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Piper TTS failed: {result.stderr.decode('utf-8', errors='ignore')}")

    with open(out_path, "rb") as f:
        audio_bytes = f.read()

    Path(out_path).unlink(missing_ok=True)
    return audio_bytes


def is_valid_wav(audio_bytes: bytes) -> bool:
    """Basic sanity check before sending a clip to Whisper - catches empty/too-short recordings."""
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            tmp.write(audio_bytes)
            tmp.flush()
            with wave.open(tmp.name, "rb") as w:
                return w.getnframes() > 0
    except Exception:
        return False

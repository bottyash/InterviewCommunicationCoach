# Interview Communication Coach — POC

An interview bot that scores communication quality from a transcript
(or audio recording) and tracks whether previously flagged issues
improve, stay the same, or worsen across sessions.

## Architecture

```
Live chat with bot (text, cascaded voice, or native speech-to-speech)
   OR  upload transcript.txt  OR  upload audio file
              |
              v
   1. Ingest
      - live (text): bot converses turn-by-turn (chat.py)
      - live (cascaded voice): mic -> faster-whisper -> chat.py -> Piper TTS -> speaker,
        one turn at a time, push-to-talk (voice.py)
      - live (native speech-to-speech): Kyutai Moshi, full-duplex, real-time,
        run in its own web UI (moshi_native.py); transcript pasted back in afterward
      - text upload: read directly
      - audio upload: transcribe locally with faster-whisper
              |
              v
   2. Load History
      - SQLite: fetch most recent session's open issues
      - for this candidate_id
              |
              v
   3. Analyze
      - single call to a local open-source LLM (Llama 3.1 8B via Ollama)
      - input: transcript + prior open issues
      - output: structured JSON (Pydantic-validated):
          - communication scores
          - verdict per prior issue (improved/unchanged/worse + evidence)
          - any new issues
          - plain-language summary
              |
              v
   4. Save + Report
      - write new session row to SQLite
      - render report + score trend in Streamlit
```

No agent framework or orchestration layer is used. The workflow is a
transcript-in, report-out pipeline (four sequential function calls),
not a multi-turn stateful conversation, so a graph/agent library like
LangGraph would add structure this problem doesn't need.

## Why these choices

- **SQLite, single table, JSON columns for nested data.** Enough to
  prove "iterative feedback across sessions" without a multi-table
  relational model a POC doesn't need.
- **Pydantic schema for the LLM output.** This is the one part of the
  system where structure actually matters — the app programmatically
  branches on issue verdicts, so free-text output isn't safe to trust.
- **Open-weight model via Ollama, run locally.** Satisfies the open
  source model requirement. Swapping to a hosted endpoint (Groq, vLLM
  server) for scale is a one-line change to `MODEL_NAME` and the
  client call — not built here on purpose, since it's not needed at
  POC scale.
- **chat.py is separate from analyze.py.** The live conversation uses
  plain, unstructured chat replies turn by turn (a real interviewer
  doesn't talk in JSON). Only after the conversation ends does the
  transcript get passed to the one structured scoring call in
  `analyze.py`. Keeping these separate means the conversational
  persona prompt and the scoring prompt can be tuned independently.
- **Two voice modes, deliberately different architectures.**
  - *Cascaded* (`voice.py`): mic clip -> faster-whisper -> the same
    `chat.py` reply logic -> Piper TTS -> playback. Turn-based
    (push-to-talk), CPU-viable, and produces a clean text transcript
    at every step - it plugs directly into the existing scoring
    pipeline with zero changes to `analyze.py`.
  - *Native speech-to-speech* (`moshi_native.py`): Kyutai's Moshi is a
    genuinely different architecture - a single model that thinks in
    speech tokens, full-duplex (listens and speaks simultaneously,
    ~200ms latency). It does not fit Streamlit's request/response
    rerun model, so this mode launches Moshi's own real-time web UI
    as a subprocess (embedded via iframe) rather than faking a
    streaming experience through Streamlit widgets. The user has the
    actual live conversation there, then pastes the transcript back
    in to get scored by the same pipeline as every other mode. This
    is a real architectural seam worth stating plainly rather than
    hiding: true full-duplex voice belongs in a dedicated
    client/WebSocket app, not a Streamlit POC, and this integration
    is honest about that boundary while still meeting the requirement.
- **faster-whisper for audio.** Only invoked if the candidate uploads
  audio instead of a transcript; local, open-source, standard choice
  for local Whisper transcription.

## Setup

1. Install [Ollama](https://ollama.com) and pull a model:
   ```
   ollama pull llama3.2:3b
   ```
2. Install Python dependencies:
   ```
   pip install -r requirements.txt
   ```
3. For **cascaded voice mode**: install Piper and download a voice
   model (e.g. `en_US-lessac-medium.onnx`) from the
   [Piper voices repo](https://github.com/rhasspy/piper), place it at
   `voices/en_US-lessac-medium.onnx` (or update `PIPER_VOICE_PATH` in
   `voice.py`).
4. For **native speech-to-speech mode**: install Moshi.
   - Mac (Apple Silicon): `pip install moshi_mlx`
   - CUDA GPU: `pip install moshi`
5. Run the app:
   ```
   streamlit run app.py
   ```
6. Enter a candidate ID, then either:
   - pick **Live conversation**, choose a topic and an input method
     (text, cascaded voice, or native speech-to-speech), have the
     conversation, then get feedback, or
   - pick **Upload transcript** / **Upload audio** and click Analyze.
7. Run a second session with the same candidate ID to see the
   improvement tracking in action.

## Hardware note

Tested target machines: a MacBook Air M5 (24GB unified memory) and a
Victus laptop (Ryzen 7840HS, RTX 3050 6GB VRAM). The Mac is the better
fit for this project - unified memory means there's no hard VRAM
ceiling shared between the LLM, Whisper, and Moshi, and Kyutai ships
an MLX-native build of Moshi built specifically for Apple Silicon. On
the 3050, 6GB VRAM is tight for an 8B LLM alone, let alone running
Moshi (7B) alongside it - expect to rely more on CPU offload and
smaller/more aggressively quantized models on that machine.

## Known limitations (intentional, for POC scope)

- 8B-class open models are less reliable at strict JSON schema
  adherence than hosted frontier models — `analyze.py` retries up to
  3 times on validation failure, but this is not bulletproof at scale.
- No dedupe of semantically similar issues across sessions (e.g.
  "excessive hedging" vs "says 'I think' often" could be logged as
  two separate issues). At production scale this would use embedding
  similarity to merge them; skipped here as out of scope for a POC.
- Single-file SQLite is not concurrent-write safe; fine for a POC
  demo, would move to Postgres for multi-user production use.
- Cascaded voice mode is turn-based (push-to-talk), not continuously
  listening - acceptable for a POC, but a production voice product
  would want silence-detection auto-stop for a more fluid feel.
- Native speech-to-speech mode requires the user to manually paste
  the transcript back into the app after the Moshi session ends,
  since Moshi's own UI doesn't hand a transcript back programmatically
  in this integration. A production version would capture Moshi's
  "inner monologue" text stream directly instead.

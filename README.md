# Interview Communication Coach

An interview bot that scores communication quality from a conversation
(typed, voice, or uploaded transcript/audio) and tracks whether
previously flagged issues improve, stay the same, or worsen across
sessions  with a dashboard to see progress on each metric over time.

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
      - single call to a local open-source LLM (Llama 3.2 3B via Ollama)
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
              |
              v
   5. Progress Dashboard (dashboard.py)
      - pulls every saved session for a candidate
      - score trend chart per metric, first-vs-latest delta
      - issue tracker: every issue ever flagged, aggregated by
        description, with status/category/severity and how many
        sessions it's appeared in
```

**File map**

| File | Role |
|---|---|
| `app.py` | Streamlit UI, mode switching, wires everything together |
| `chat.py` | Live turn-by-turn conversation logic (topics, plain-text replies) |
| `analyze.py` | The one structured scoring call (prompt building, Pydantic validation, retry) |
| `schema.py` | Pydantic models for the structured LLM output |
| `db.py` | SQLite storage, single table, JSON columns for nested data |
| `voice.py` | Cascaded voice I/O: faster-whisper (STT) + Piper (TTS) |
| `moshi_native.py` | Native speech-to-speech via Kyutai Moshi (launches its own web UI) |
| `dashboard.py` | Aggregates all sessions for a candidate into trends + issue tracker |

No agent framework or orchestration layer is used. The workflow is a
transcript-in, report-out pipeline (sequential function calls), not a
multi-turn stateful agent graph, so a graph/agent library like
LangGraph would add structure this problem doesn't need.

## Why these choices

- **SQLite, single table, JSON columns for nested data.** Enough to
  prove "iterative feedback across sessions" without a multi-table
  relational model a POC doesn't need.
- **Pydantic schema for the LLM output.** This is the one part of the
  system where structure actually matters  the app programmatically
  branches on issue verdicts, so free-text output isn't safe to trust.
- **Open-weight model via Ollama, run locally (Llama 3.2 3B).**
  Satisfies the open source model requirement, and is small enough to
  run comfortably on modest hardware (CPU-viable, low memory
  footprint). Swapping to a larger model (Llama 3.1 8B, Mistral 7B)
  or a hosted endpoint for scale is a one-line change to `MODEL_NAME`
   not built here on purpose, since it's not needed at POC scale.
  Trade-off worth noting: a 3B model is less reliable at strict JSON
  schema adherence than larger models, which is why `analyze.py`
  retries on validation failure instead of assuming first-pass success.
- **Two voice modes, deliberately different architectures.**
  - *Cascaded* (`voice.py`): mic clip -> faster-whisper -> the same
    `chat.py` reply logic -> Piper TTS -> playback. Turn-based
    (push-to-talk), CPU-viable, and produces a clean text transcript
    at every step - it plugs directly into the existing scoring
    pipeline with zero changes to `analyze.py`. This is also the only
    voice mode actually backed by the local LLM and by chat.py's
    topic/persona prompts.
  - *Native speech-to-speech* (`moshi_native.py`): Kyutai's Moshi is a
    genuinely different architecture - a single fused model that
    thinks in speech tokens, full-duplex (listens and speaks
    simultaneously, ~200ms latency). It does not use the local Ollama
    LLM and cannot be wired to it  Moshi's dialogue generation is
    baked into the model itself, with no text-level seam to inject an
    external LLM's output. It also does no echo cancellation, so it
    can talk over the user or drift off-topic  documented behavior
    of the raw open-source demo, not a bug in this integration. It
    also doesn't fit Streamlit's request/response rerun model, so
    this mode launches Moshi's own real-time web UI as a subprocess
    (embedded via iframe) rather than faking a streaming experience
    through Streamlit widgets. The user has the actual live
    conversation there, then pastes the transcript back in to get
    scored by the same pipeline as every other mode. This mode exists
    to demonstrate what a true native speech-to-speech model looks
    like; the cascaded mode is the one for controllable, topic-
    grounded, local-LLM-backed conversation.
- **faster-whisper for audio.** Local, open-source, standard choice
  for local Whisper transcription.
- **Progress dashboard as its own module.** Keeps the aggregation
  logic (score trends, issue tracker) out of `app.py` and reusable 
  it just reads what `db.py` already stores, no new schema needed.
  Issues are matched across sessions by exact description text (same
  matching `analyze.py` already relies on for `prior_issue_evaluations`);
  a production version would dedupe near-duplicate phrasings with
  embedding similarity instead  noted as a known limitation below.

## Setup

1. Install [Ollama](https://ollama.com) and pull the model:
   ```
   ollama pull llama3.2:3b
   ```
2. Install Python dependencies:
   ```
   pip install -r requirements.txt
   ```
3. For **cascaded voice mode**: install Piper and download a voice
   model:
   ```
   mkdir -p voices
   python3 -m piper.download_voices en_US-lessac-medium --data-dir voices
   ```
   (or place `en_US-lessac-medium.onnx` and its `.onnx.json` config
   manually  both files are required  and update `PIPER_VOICE_PATH`
   in `voice.py` if you use a different voice or location.)
4. For **native speech-to-speech mode**: install Moshi.
   - Mac (Apple Silicon, Python ≥3.10, 3.12 recommended): `pip install moshi_mlx`
   - CUDA GPU: `pip install moshi`
5. Run the app:
   ```
   streamlit run app.py
   ```
   (Streamlit apps must be launched with `streamlit run`, not `python app.py`.)
6. Enter a candidate ID, then either:
   - pick **Live conversation**, choose a topic and an input method
     (text, cascaded voice, or native speech-to-speech), have the
     conversation, then get feedback, or
   - pick **Upload transcript** / **Upload audio** and click Analyze.
7. Run a second session with the same candidate ID, then open
   **Progress Dashboard** to see score trends and the issue tracker
   across sessions.

## Hardware note

Tested target machines: a MacBook Air M5 (24GB unified memory) and a
Victus laptop (Ryzen 7840HS, RTX 3050 6GB VRAM). The Mac is the better
fit for this project  unified memory means there's no hard VRAM
ceiling shared between the LLM, Whisper, and Moshi, and Kyutai ships
an MLX-native build of Moshi built specifically for Apple Silicon. On
the 3050, 6GB VRAM is tight if running Moshi (7B) alongside the LLM 
Llama 3.2 3B specifically eases this pressure a lot compared to an 8B
model, since it fits comfortably even on the 3050 with room to spare.

## Known limitations (intentional, for POC scope)

- A 3B open model is less reliable at strict JSON schema adherence
  than larger or hosted frontier models  `analyze.py` retries up to
  3 times on validation failure, but this is not bulletproof at scale.
  If output quality matters more than footprint for your demo, Llama
  3.1 8B or Mistral 7B are easy drop-in upgrades (`MODEL_NAME` in
  `analyze.py` and `chat.py`).
- No dedupe of semantically similar issues across sessions (e.g.
  "excessive hedging" vs "says 'I think' often" could be logged as
  two separate issues, and show as two separate rows in the
  dashboard's issue tracker). At production scale this would use
  embedding similarity to merge them; skipped here as out of scope.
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
- Moshi mode does NOT and cannot use the local Ollama LLM or the
  interview topics/personas defined in chat.py. Moshi is a single
  fused model where listening, dialogue generation, and speaking are
  one process - there's no seam to inject an external LLM's output
  into it without fine-tuning the model itself, which is out of scope
  for this POC. It also does no echo cancellation, so it can talk
  over the user or drift off-topic - documented behavior of the raw
  open-source demo, not a bug in this integration. This mode exists
  to demonstrate a true native speech-to-speech model; the cascaded
  voice mode is the one with local-LLM-backed, topic-grounded control.
"""
Streamlit POC: have a live conversation with the bot, or upload a
transcript/audio file, get communication feedback, and see whether
previously flagged issues have improved across sessions.

Run with: streamlit run app.py
"""

import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import json
import platform

from db import init_db, get_open_issues, save_session, get_all_sessions
from analyze import run_analysis
from chat import TOPICS, get_bot_reply, format_transcript
import voice
import moshi_native
from dashboard import render_dashboard

st.set_page_config(page_title="Interview Communication Coach", layout="centered")
init_db()

st.title("Interview Communication Coach")
st.caption("Talk to the bot or upload a transcript, get scored, and track improvement across sessions.")

candidate_id = st.text_input("Candidate ID / Name", placeholder="e.g. yash_parmar")

mode = st.radio(
    "Mode",
    ["Live conversation", "Upload transcript", "Upload audio", "Progress Dashboard"],
    horizontal=True,
)


def render_report(result, session_num):
    st.success(f"Session {session_num} analyzed and saved.")

    st.header(f"Session {session_num} Report")
    st.subheader("Summary")
    st.write(result.overall_summary)

    st.subheader("Communication Scores")
    scores_dict = result.scores.model_dump()
    cols = st.columns(len(scores_dict))
    for col, (k, v) in zip(cols, scores_dict.items()):
        col.metric(k.replace("_", " ").title(), v)

    if result.prior_issue_evaluations:
        st.subheader("Progress on Previously Flagged Issues")
        for ev in result.prior_issue_evaluations:
            icon = {"improved": "🟢", "unchanged": "🟡", "worse": "🔴"}[ev.verdict.value]
            st.markdown(f"{icon} **{ev.issue_description}** — *{ev.verdict.value}*")
            st.caption(f"Evidence: {ev.evidence}")

    if result.new_issues:
        st.subheader("New Issues Flagged This Session")
        for ni in result.new_issues:
            st.markdown(f"**[{ni.severity.upper()}] {ni.category}** — {ni.description}")
            st.caption(f"Evidence: {ni.evidence}")

    all_sessions = get_all_sessions(candidate_id)
    if len(all_sessions) > 1:
        st.subheader("Score Trend Across Sessions")
        trend_rows = []
        for s in all_sessions:
            row = {"session": s["session_num"]}
            row.update(json.loads(s["scores_json"]))
            trend_rows.append(row)
        df = pd.DataFrame(trend_rows).set_index("session")
        numeric_cols = [c for c in df.columns if c != "filler_word_frequency"]
        st.line_chart(df[numeric_cols])


def run_pipeline_and_render(transcript_text: str):
    with st.spinner("Loading history and running analysis..."):
        prior_issues = get_open_issues(candidate_id)

        try:
            result = run_analysis(transcript_text, prior_issues)
        except RuntimeError as e:
            st.error(str(e))
            st.stop()

        merged_issues = []
        for ev in result.prior_issue_evaluations:
            merged_issues.append(
                {
                    "description": ev.issue_description,
                    "status": ev.new_status.value,
                    "last_verdict": ev.verdict.value,
                    "evidence": ev.evidence,
                }
            )
        for ni in result.new_issues:
            merged_issues.append(
                {
                    "description": ni.description,
                    "status": "open",
                    "category": ni.category,
                    "severity": ni.severity,
                    "evidence": ni.evidence,
                }
            )

        session_num = save_session(
            candidate_id=candidate_id,
            transcript=transcript_text,
            scores=result.scores.model_dump(),
            issues=merged_issues,
            summary=result.overall_summary,
        )

    render_report(result, session_num)


# ---------------- Live conversation mode ----------------
if mode == "Live conversation":
    topic = st.selectbox("Conversation topic", list(TOPICS.keys()))

    input_method = st.radio(
        "Input method",
        ["Text", "Voice (cascaded: Whisper + LLM + Piper)", "Voice (native speech-to-speech: Moshi)"],
        horizontal=False,
    )

    if "messages" not in st.session_state or st.session_state.get("topic") != topic:
        st.session_state.messages = []
        st.session_state.topic = topic

    # ---------- Native speech-to-speech (Moshi) ----------
    if input_method == "Voice (native speech-to-speech: Moshi)":
        st.warning(
            "Moshi is a full-duplex streaming model and doesn't fit Streamlit's "
            "request/response model. Instead, this launches Moshi's own real-time "
            "web UI below - have the actual conversation there, then paste the "
            "transcript back here so it can be scored by the same feedback pipeline.\n\n"
            "**Important:** Moshi is a single fused model, not a pipeline - it does "
            "NOT use your local Ollama LLM or the interview topics/personas defined "
            "in chat.py, and there is no way to wire an external LLM into it (its "
            "dialogue generation is baked into the model itself). It also does no "
            "echo cancellation, so it may talk over you or drift off-topic - that's "
            "expected behavior for the raw open-source model, not a bug in this app. "
            "For a controllable, topic-grounded, local-LLM-backed conversation, use "
            "'Voice (cascaded)' instead - this mode exists to demonstrate a true "
            "native speech-to-speech model, not to replace the cascaded pipeline."
        )
        is_mac = platform.system() == "Darwin"
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Start Moshi server"):
                with st.spinner("Starting Moshi (first run may take a while to load weights)..."):
                    ok, msg = moshi_native.start_moshi_server(mac=is_mac)
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)
        with col2:
            if st.button("Stop Moshi server"):
                moshi_native.stop_moshi_server()
                st.info("Moshi server stopped.")

        components.iframe(moshi_native.get_moshi_url(), height=500)

        pasted_transcript = st.text_area(
            "Paste the conversation transcript from your Moshi session",
            height=200,
        )
        if st.button("Get Feedback on This Conversation", type="primary", disabled=not (candidate_id and pasted_transcript.strip())):
            run_pipeline_and_render(pasted_transcript.strip())

    # ---------- Cascaded voice (Whisper + LLM + Piper) ----------
    elif input_method == "Voice (cascaded: Whisper + LLM + Piper)":
        try:
            from audio_recorder_streamlit import audio_recorder
        except ImportError:
            st.error("Missing dependency. Run: pip install audio-recorder-streamlit")
            st.stop()

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])

        st.caption("Click the mic, speak, click again to stop.")
        audio_bytes = audio_recorder(pause_threshold=2.0, text="", key=f"recorder_{len(st.session_state.messages)}")

        if audio_bytes and candidate_id:
            with st.spinner("Transcribing..."):
                user_text = voice.transcribe_audio_bytes(audio_bytes)

            if user_text:
                st.session_state.messages.append({"role": "user", "content": user_text})
                with st.chat_message("user"):
                    st.write(user_text)

                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        reply = get_bot_reply(topic, st.session_state.messages)
                    st.write(reply)
                    with st.spinner("Synthesizing speech..."):
                        try:
                            reply_audio = voice.synthesize_speech(reply)
                            st.audio(reply_audio, format="audio/wav", autoplay=True)
                        except RuntimeError as e:
                            st.warning(f"TTS unavailable, showing text only: {e}")
                st.session_state.messages.append({"role": "assistant", "content": reply})

        if st.session_state.messages:
            if st.button("End Conversation & Get Feedback", type="primary"):
                transcript_text = format_transcript(st.session_state.messages)
                run_pipeline_and_render(transcript_text)
                st.session_state.messages = []

    # ---------- Text ----------
    else:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])

        user_input = st.chat_input("Type your response...", disabled=not candidate_id)
        if user_input:
            st.session_state.messages.append({"role": "user", "content": user_input})
            with st.chat_message("user"):
                st.write(user_input)

            with st.chat_message("assistant"):
                with st.spinner("..."):
                    reply = get_bot_reply(topic, st.session_state.messages)
                st.write(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})

        if st.session_state.messages:
            if st.button("End Conversation & Get Feedback", type="primary"):
                transcript_text = format_transcript(st.session_state.messages)
                run_pipeline_and_render(transcript_text)
                st.session_state.messages = []

# ---------------- Upload transcript mode ----------------
elif mode == "Upload transcript":
    uploaded_txt = st.file_uploader("Upload transcript (.txt)", type=["txt"])
    pasted = st.text_area("...or paste transcript directly", height=200)
    transcript_text = None
    if uploaded_txt is not None:
        transcript_text = uploaded_txt.read().decode("utf-8")
    elif pasted.strip():
        transcript_text = pasted.strip()

    if st.button("Analyze", type="primary", disabled=not (candidate_id and transcript_text)):
        run_pipeline_and_render(transcript_text)

# ---------------- Upload audio mode ----------------
elif mode == "Upload audio":
    uploaded_audio = st.file_uploader("Upload audio (.mp3, .wav, .m4a)", type=["mp3", "wav", "m4a"])
    transcript_text = None
    if uploaded_audio is not None:
        st.info("Transcribing with faster-whisper (local, open-source)...")
        try:
            from faster_whisper import WhisperModel

            with open("temp_audio", "wb") as f:
                f.write(uploaded_audio.read())

            whisper_model = WhisperModel("base", device="cpu", compute_type="int8")
            segments, _ = whisper_model.transcribe("temp_audio")
            transcript_text = " ".join(seg.text for seg in segments)
            st.success("Transcription complete.")
            with st.expander("View transcript"):
                st.write(transcript_text)
        except ImportError:
            st.error("faster-whisper not installed. Run: pip install faster-whisper")

    if st.button("Analyze", type="primary", disabled=not (candidate_id and transcript_text)):
        run_pipeline_and_render(transcript_text)

# ---------------- Progress Dashboard mode ----------------
else:
    from db import get_all_candidate_ids

    known_ids = get_all_candidate_ids()
    if known_ids:
        default_index = known_ids.index(candidate_id) if candidate_id in known_ids else 0
        dashboard_candidate = st.selectbox("Candidate", known_ids, index=default_index)
    else:
        dashboard_candidate = candidate_id

    if dashboard_candidate:
        render_dashboard(dashboard_candidate)
    else:
        st.info("No sessions recorded yet. Complete a conversation or analysis first.")
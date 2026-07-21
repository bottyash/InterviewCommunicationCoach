"""
Progress dashboard: aggregates all sessions for a candidate into
score trends and an issue tracker, so improvement over time is
visible in one place instead of only in each session's report.

Note on issue matching across sessions: issues are matched by exact
description text (that's what analyze.py's prior_issue_evaluations
already ties back to). This is a POC-level approximation - if the
model phrases the same underlying issue differently across sessions,
it'll show up as two separate rows here rather than one continuous
thread. A production version would dedupe with embedding similarity
(see the README's noted limitations); out of scope for this POC.
"""

import json
import streamlit as st
import pandas as pd

from db import get_all_sessions

FILLER_RANK = {"low": 1, "medium": 2, "high": 3}


def render_dashboard(candidate_id: str):
    sessions = get_all_sessions(candidate_id)

    if not sessions:
        st.info("No sessions recorded yet for this candidate. Run a conversation or upload a transcript first.")
        return

    st.header(f"Progress Dashboard — {candidate_id}")
    st.caption(f"{len(sessions)} session(s) recorded.")

    # ---------- Score trends ----------
    st.subheader("Score Trend Across Sessions")
    trend_rows = []
    for s in sessions:
        scores = json.loads(s["scores_json"])
        row = {"session": s["session_num"], "date": s["created_at"][:10]}
        row.update(scores)
        trend_rows.append(row)
    df = pd.DataFrame(trend_rows).set_index("session")

    numeric_cols = [c for c in df.columns if c not in ("date", "filler_word_frequency")]
    st.line_chart(df[numeric_cols])

    if "filler_word_frequency" in df.columns:
        st.caption("Filler word frequency (low is better):")
        filler_df = df[["filler_word_frequency"]].copy()
        filler_df["level"] = filler_df["filler_word_frequency"].map(FILLER_RANK)
        st.line_chart(filler_df[["level"]])

    # Latest vs first, quick delta view
    if len(sessions) > 1:
        st.subheader("Change: First Session → Most Recent")
        first_scores = json.loads(sessions[0]["scores_json"])
        last_scores = json.loads(sessions[-1]["scores_json"])
        cols = st.columns(len(numeric_cols))
        for col, metric in zip(cols, numeric_cols):
            delta = last_scores[metric] - first_scores[metric]
            col.metric(
                metric.replace("_", " ").title(),
                last_scores[metric],
                delta=f"{delta:+d}",
            )

    # ---------- Issue tracker ----------
    st.subheader("Issue Tracker")

    issue_threads = {}  # description -> {category, severity, first_session, status, sessions_seen}
    for s in sessions:
        issues = json.loads(s["issues_json"])
        for issue in issues:
            desc = issue["description"]
            if desc not in issue_threads:
                issue_threads[desc] = {
                    "description": desc,
                    "category": issue.get("category", "-"),
                    "severity": issue.get("severity", "-"),
                    "first_session": s["session_num"],
                    "status": issue.get("status", "open"),
                    "last_verdict": issue.get("last_verdict", "-"),
                    "sessions_seen": 1,
                }
            else:
                issue_threads[desc]["status"] = issue.get("status", issue_threads[desc]["status"])
                issue_threads[desc]["last_verdict"] = issue.get("last_verdict", issue_threads[desc]["last_verdict"])
                issue_threads[desc]["sessions_seen"] += 1

    if not issue_threads:
        st.write("No issues have been flagged yet.")
        return

    issue_df = pd.DataFrame(issue_threads.values())

    open_count = (issue_df["status"] == "open").sum()
    resolved_count = (issue_df["status"] == "resolved").sum()
    total = len(issue_df)

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Issues Flagged", total)
    c2.metric("Resolved", resolved_count)
    c3.metric("Still Open", open_count)

    status_filter = st.radio("Show", ["All", "Open only", "Resolved only"], horizontal=True)
    if status_filter == "Open only":
        display_df = issue_df[issue_df["status"] == "open"]
    elif status_filter == "Resolved only":
        display_df = issue_df[issue_df["status"] == "resolved"]
    else:
        display_df = issue_df

    st.dataframe(
        display_df[["description", "category", "severity", "status", "last_verdict", "first_session", "sessions_seen"]]
        .rename(columns={
            "description": "Issue",
            "category": "Category",
            "severity": "Severity",
            "status": "Status",
            "last_verdict": "Last Verdict",
            "first_session": "First Flagged (Session)",
            "sessions_seen": "Times Seen",
        })
        .sort_values("Status"),
        use_container_width=True,
        hide_index=True,
    )
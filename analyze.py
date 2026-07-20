"""
Core analysis step: takes a transcript + prior open issues,
calls the local open-source model (via Ollama), and returns a
validated SessionAnalysis object.
"""

import json
import ollama
from pydantic import ValidationError
from schema import SessionAnalysis

MODEL_NAME = "llama3.2:3b"  # swap for "mistral:7b" or any local Ollama model

SYSTEM_PROMPT = """You are an expert interview communication coach.
You will be given an interview transcript and a list of previously flagged
communication issues (may be empty if this is the candidate's first session).

Your job:
1. Score the candidate's communication in this transcript.
2. For EVERY issue in the prior issues list, give an explicit verdict
   (improved / unchanged / worse) with a specific quote or moment from
   THIS transcript as evidence. Do not skip any prior issue.
3. Identify any NEW communication issues not already in the prior list.
4. Write a short, plain-language summary for the candidate.

Respond with ONLY valid JSON matching the required schema. No preamble,
no markdown fences, no extra commentary.
"""


def build_user_prompt(transcript: str, prior_issues: list) -> str:
    prior_issues_text = json.dumps(prior_issues, indent=2) if prior_issues else "[]"
    return f"""PRIOR OPEN ISSUES:
{prior_issues_text}

TRANSCRIPT TO ANALYZE:
{transcript}

Return your analysis as JSON matching this schema:
{json.dumps(SessionAnalysis.model_json_schema(), indent=2)}
"""


def run_analysis(transcript: str, prior_issues: list, max_retries: int = 3) -> SessionAnalysis:
    """
    Calls the local model and validates the output against SessionAnalysis.
    Retries with the validation error fed back in, since small open-weight
    models (8B class) are noticeably less reliable at strict schema
    adherence than larger hosted models.
    """
    user_prompt = build_user_prompt(transcript, prior_issues)
    last_error = None

    for attempt in range(max_retries):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        if last_error:
            messages.append(
                {
                    "role": "user",
                    "content": f"Your previous response failed validation with this error:\n{last_error}\nPlease return corrected JSON only.",
                }
            )

        response = ollama.chat(
            model=MODEL_NAME,
            messages=messages,
            format=SessionAnalysis.model_json_schema(),
        )

        raw_content = response["message"]["content"]

        try:
            return SessionAnalysis.model_validate_json(raw_content)
        except ValidationError as e:
            last_error = str(e)
            continue

    raise RuntimeError(f"Model failed to produce valid structured output after {max_retries} attempts. Last error: {last_error}")

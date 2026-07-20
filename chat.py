"""
Live conversational bot logic. Separate from analyze.py on purpose:
this module handles the turn-by-turn chat (plain text replies), while
analyze.py handles the one structured scoring call that runs after
the conversation ends.
"""

import ollama

CHAT_MODEL_NAME = "llama3.2:3b"  # same open-source model as analyze.py

TOPICS = {
    "Mock behavioral interview": (
        "You are an interviewer conducting a friendly but realistic behavioral "
        "job interview. Ask one question at a time, listen to the answer, and "
        "ask a natural follow-up before moving to a new question. Cover "
        "teamwork, conflict handling, and past project ownership over the "
        "conversation. Keep your responses concise, like a real interviewer."
    ),
    "Casual conversation practice": (
        "You are a friendly conversation partner helping someone practice "
        "everyday spoken English. Talk naturally about hobbies, travel, or "
        "daily life, asking one question at a time and reacting genuinely "
        "to what they say. Keep replies short and conversational."
    ),
    "Explain a technical concept": (
        "You are a curious, non-expert listener. The user will try to explain "
        "a technical concept to you. Ask clarifying questions when something "
        "is unclear or jargon-heavy, the way a smart layperson would. Keep "
        "your responses short."
    ),
}


def get_system_prompt(topic: str) -> str:
    return TOPICS.get(topic, TOPICS["Casual conversation practice"])


def get_bot_reply(topic: str, message_history: list[dict]) -> str:
    """
    message_history: list of {"role": "user"/"assistant", "content": str}
    (system prompt is added here, not stored in session state)
    """
    messages = [{"role": "system", "content": get_system_prompt(topic)}] + message_history

    response = ollama.chat(
        model=CHAT_MODEL_NAME,
        messages=messages,
    )
    return response["message"]["content"]


def format_transcript(message_history: list[dict]) -> str:
    """Convert the chat message list into a plain transcript string for analyze.py"""
    lines = []
    for msg in message_history:
        speaker = "Candidate" if msg["role"] == "user" else "Bot"
        lines.append(f"{speaker}: {msg['content']}")
    return "\n".join(lines)

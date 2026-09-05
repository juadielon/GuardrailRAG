import pytest
from utils.memory_manager import (
    get_conversation_history_window,
    format_conversation_history,
    build_rag_prompt,
)


def test_empty_conversation_history():
    history = get_conversation_history_window([], max_turns=6)
    assert history == []
    formatted = format_conversation_history(history)
    assert formatted == "No previous conversation in this session."


def test_single_turn_excluding_last():
    messages = [{"role": "user", "content": "What is GuardrailRAG?"}]
    # When excluding last (the current query), history should be empty
    history = get_conversation_history_window(messages, max_turns=6, exclude_last=True)
    assert history == []


def test_multi_turn_history_window():
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
        {"role": "user", "content": "What is Python?"},
        {"role": "assistant", "content": "Python is a programming language."},
        {"role": "user", "content": "What was my first question?"},  # current query
    ]

    history = get_conversation_history_window(messages, max_turns=4, exclude_last=True)
    assert len(history) == 4
    assert history[0]["content"] == "Hello"
    assert history[1]["content"] == "Hi there!"
    assert history[2]["content"] == "What is Python?"
    assert history[3]["content"] == "Python is a programming language."

    formatted = format_conversation_history(history)
    assert "User: Hello" in formatted
    assert "Assistant: Hi there!" in formatted
    assert "User: What is Python?" in formatted
    assert "Assistant: Python is a programming language." in formatted


def test_sliding_window_truncation():
    messages = [
        {"role": "user", "content": "Msg 1"},
        {"role": "assistant", "content": "Resp 1"},
        {"role": "user", "content": "Msg 2"},
        {"role": "assistant", "content": "Resp 2"},
        {"role": "user", "content": "Msg 3"},
        {"role": "assistant", "content": "Resp 3"},
        {"role": "user", "content": "Msg 4"},
        {"role": "assistant", "content": "Resp 4"},
        {"role": "user", "content": "Current Query"},
    ]

    # max_turns=4 should only retain the 4 most recent turns prior to the last message
    history = get_conversation_history_window(messages, max_turns=4, exclude_last=True)
    assert len(history) == 4
    assert history[0]["content"] == "Msg 3"
    assert history[1]["content"] == "Resp 3"
    assert history[2]["content"] == "Msg 4"
    assert history[3]["content"] == "Resp 4"


def test_build_rag_prompt():
    prompt = build_rag_prompt(
        context_text="GuardrailRAG is local-first.",
        query="Can you summarize?",
        conversation_history="User: Hello\nAssistant: Welcome!",
    )

    assert "=== Session Conversation History ===" in prompt
    assert "User: Hello" in prompt
    assert "Assistant: Welcome!" in prompt
    assert "=== Context fragments ===" in prompt
    assert "GuardrailRAG is local-first." in prompt
    assert "=== Current User Question ===" in prompt
    assert "Can you summarize?" in prompt

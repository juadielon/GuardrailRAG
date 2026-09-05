from typing import List, Dict, Any


def get_conversation_history_window(
    messages: List[Dict[str, str]],
    max_turns: int = 6,
    exclude_last: bool = True
) -> List[Dict[str, str]]:
    """
    Retrieve the most recent conversation messages up to max_turns.
    
    Args:
        messages: Full list of message dicts with keys 'role' and 'content'.
        max_turns: Maximum number of recent messages to return.
        exclude_last: If True, excludes the last message (which is typically the current user query).
    
    Returns:
        Sliding window list of message dicts.
    """
    if not messages:
        return []
        
    candidate_pool = messages[:-1] if exclude_last else messages
    if not candidate_pool:
        return []
        
    return candidate_pool[-max_turns:]


def format_conversation_history(history: List[Dict[str, str]]) -> str:
    """
    Format a list of chat message dicts into a clean text block for inclusion
    in the LLM generation prompt.
    """
    if not history:
        return "No previous conversation in this session."
        
    formatted_turns = []
    for msg in history:
        role = msg.get("role", "user").capitalize()
        content = msg.get("content", "").strip()
        if content:
            formatted_turns.append(f"{role}: {content}")
            
    if not formatted_turns:
        return "No previous conversation in this session."
        
    return "\n".join(formatted_turns)


def build_rag_prompt(
    context_text: str,
    query: str,
    conversation_history: str,
    web_context: str = ""
) -> str:
    """
    Construct a unified prompt containing system guidelines, prior conversation history,
    retrieved context fragments, optional online research results, and the user's latest query.
    """
    web_section = ""
    if web_context and web_context.strip():
        web_section = f"\n=== Online Research Results ===\n{web_context.strip()}\n"

    return (
        "You are a helpful, privacy-first local assistant. Answer the user's question accurately.\n\n"
        "GUIDELINES:\n"
        "1. Prioritize information from the 'Context fragments' and 'Online Research Results' below if available.\n"
        "2. If the user refers to something discussed earlier in the conversation, consult the 'Session Conversation History'.\n"
        "3. If there is no relevant local context and no web search results, and you cannot answer from previous conversation, state so clearly.\n"
        "4. Only if the user explicitly asks for an architecture, systems, or flow diagram, "
        "format that specific diagram using a valid Markdown Mermaid code fence (```mermaid).\n\n"
        "=== Session Conversation History ===\n"
        f"{conversation_history}\n\n"
        "=== Context fragments ===\n"
        f"{context_text}\n"
        f"{web_section}\n"
        "=== Current User Question ===\n"
        f"{query}"
    )

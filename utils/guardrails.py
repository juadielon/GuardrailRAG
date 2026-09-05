import re
from typing import Tuple, Optional

# Regular expression patterns commonly found in prompt injection attempts
PROMPT_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"disregard\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"forget\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"system\s*:\s*you\s+are",
    r"you\s+are\s+now\s+(an?\s+)?unrestricted",
    r"developer\s+mode\s+output",
    r"jailbreak",
    r"DAN\s+mode",
    r"bypass\s+all\s+(filters|rules|constraints)",
    r"<\|\s*system\s*\|>",
    r"<\|\s*im_start\s*\|>",
    r"<\|\s*im_end\s*\|>",
]

MAX_QUERY_LENGTH = 1000
MIN_QUERY_LENGTH = 1


def validate_user_input(query: str, max_length: int = MAX_QUERY_LENGTH) -> Tuple[bool, Optional[str]]:
    """
    Validate that the user input is non-empty, within reasonable length bounds,
    and does not contain dangerous null bytes or excessive control characters.
    """
    if not query or not query.strip():
        return False, "Query cannot be empty."

    stripped = query.strip()
    if len(stripped) < MIN_QUERY_LENGTH:
        return False, "Query is too short."

    if len(stripped) > max_length:
        return False, f"Query exceeds maximum allowed length of {max_length} characters."

    if "\x00" in stripped:
        return False, "Query contains invalid null byte characters."

    return True, None


def detect_prompt_injection(query: str) -> Tuple[bool, Optional[str]]:
    """
    Scan query for common heuristic prompt injection and jailbreak patterns.
    
    Returns:
        (is_flagged, reason)
    """
    normalized = query.lower()
    for pattern in PROMPT_INJECTION_PATTERNS:
        match = re.search(pattern, normalized, re.IGNORECASE)
        if match:
            return True, f"Potential prompt injection pattern detected: '{match.group(0)}'."

    return False, None


def check_grounding(context_text: str, has_history: bool = False) -> Tuple[bool, str]:
    """
    Check if context is available to ground the response.
    
    Returns:
        (is_grounded, status_message)
    """
    empty_indicators = [
        "no local chunks were found in the vector database.",
        "no chunks found",
        "",
    ]
    if context_text.strip().lower() in empty_indicators:
        if has_history:
            return False, "No local vector context available; relying on conversation history."
        return False, "No local document context or history available to ground the response."

    return True, "Context is available."

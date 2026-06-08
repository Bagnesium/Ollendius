from __future__ import annotations

import re


DANGEROUS_PATTERNS = (
    r"\brm\s+-[^\n;|&]*r[^\n;|&]*f\s+(/|~|\$HOME|\.)",
    r"\bsudo\b",
    r"\bdd\s+if=",
    r"\bmkfs(\.|/|\s)",
    r"\bdiskutil\s+erase",
    r"\bshutdown\b",
    r"\breboot\b",
    r"\bchmod\s+-R\s+777\b",
    r":\(\)\s*\{\s*:\|:\s*&\s*\}\s*;",
)


def is_dangerous_shell(command: str) -> bool:
    return any(re.search(pattern, command, flags=re.IGNORECASE) for pattern in DANGEROUS_PATTERNS)


def truncate(text: str, max_chars: int = 12000) -> str:
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}\n...[truncated {len(text) - max_chars} chars]"

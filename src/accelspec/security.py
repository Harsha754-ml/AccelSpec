"""Redact likely private material in shareable text and reject terminal controls."""

import re

_PRIVATE = re.compile(
    r"(?i)(?<!\w)(?:[a-z]:[\\/]|\\\\|(?:file|https?|ssh)://)[^\r\n,;]*"
    r"|(?<!\w)/(?:[^/\s<>]+/)+[^\s<>]*"
    r"|[\w.+-]+@[\w.-]+\.[a-z]{2,}"
    r"|\b(?:[\w-]+[_-])?(?:token|password|secret|api[_-]?key|authorization)[\"']?\s*[:=]\s*"
    r"(?:bearer\s+|basic\s+)?(?:\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|\S+)"
)
_CONTROLS = re.compile(r"[\x00-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")


def shareable_text(value: str) -> str:
    return _PRIVATE.sub("[redacted]", _CONTROLS.sub(" ", value))

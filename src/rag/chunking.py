"""Speaker-level earnings call transcript segmentation (REQ-RAG-001).

Splits raw earnings call transcripts into distinct chunks grouped explicitly by speaker
so dialogue from the 'CEO' and 'CFO' is never combined into a single unsegmented string.
"""

from __future__ import annotations

import re


_SPEAKER_PATTERN = re.compile(
    r"^\s*\[?(?P<speaker>CEO|CFO|COO|CTO|Operator|Analyst(?:\s+[A-Za-z]+)?|Chief\s+Executive\s+Officer|Chief\s+Financial\s+Officer)\]?\s*[:\-]\s*(?P<content>.+)$",
    re.IGNORECASE,
)


def _normalize_speaker_role(raw_label: str) -> str:
    upper = raw_label.strip().upper()
    if "CEO" in upper or "CHIEF EXECUTIVE" in upper:
        return "CEO"
    if "CFO" in upper or "CHIEF FINANCIAL" in upper:
        return "CFO"
    if "ANALYST" in upper:
        return "Analyst"
    if "OPERATOR" in upper:
        return "Operator"
    return raw_label.strip()


def split_by_speaker(transcript: str) -> list[dict[str, str]]:
    """Segment raw earnings call transcript text into distinct speaker-tagged chunks (REQ-RAG-001).

    Guardrail:
        Never combines dialogue from the 'CEO' and 'CFO' into a single unsegmented string.
        Each returned dictionary contains:
        - `'speaker'`: Canonical role (`'CEO'`, `'CFO'`, `'Analyst'`, etc.)
        - `'metadata_tag'`: Explicit tag `'Speaker: <ROLE>'`
        - `'section'`: `'Q&A'` or `'Prepared Remarks'`
        - `'text'`: Isolated utterance text for that speaker turn
    """
    if not transcript or not transcript.strip():
        return []

    chunks: list[dict[str, str]] = []
    current_speaker: str | None = None
    current_lines: list[str] = []
    current_section = "Prepared Remarks"

    for raw_line in transcript.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if "Q&A" in line.upper() or "QUESTION-AND-ANSWER" in line.upper() or "QUESTIONS AND ANSWERS" in line.upper():
            current_section = "Q&A"
            if ":" not in line:
                continue

        match = _SPEAKER_PATTERN.match(line)
        if match:
            role = _normalize_speaker_role(match.group("speaker"))
            content = match.group("content").strip()
            if role == "Analyst":
                current_section = "Q&A"

            if current_speaker is not None and current_lines:
                chunks.append(
                    {
                        "speaker": current_speaker,
                        "metadata_tag": f"Speaker: {current_speaker}",
                        "section": current_section,
                        "text": " ".join(current_lines).strip(),
                    }
                )
            current_speaker = role
            current_lines = [content] if content else []
        else:
            if current_speaker is None:
                current_speaker = "Narrator"
            current_lines.append(line)

    if current_speaker is not None and current_lines:
        chunks.append(
            {
                "speaker": current_speaker,
                "metadata_tag": f"Speaker: {current_speaker}",
                "section": current_section,
                "text": " ".join(current_lines).strip(),
            }
        )

    return chunks

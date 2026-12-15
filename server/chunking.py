"""
Split passages into sentence-aligned chunks. Search matches the small chunk; the
record it came from stays the unit that is cited.
"""

import re
from typing import List

# The embedder reads 256 tokens; Devanagari runs about 3 characters per token.
CHUNK_CHARS = 600

SENTENCE_END_RE = re.compile(r"(?<=[।॥?!])\s+|(?<=[A-Za-z]\.)\s+")


def split(text: str, max_chars: int = CHUNK_CHARS) -> List[str]:
    """Pack whole sentences into chunks of at most `max_chars`, in order."""
    chunks: List[str] = []
    current = ""
    for sentence in SENTENCE_END_RE.split(" ".join(text.split())):
        while len(sentence) > max_chars:
            cut = sentence.rfind(" ", 0, max_chars + 1)
            if cut <= 0:
                cut = max_chars
            if current:
                chunks.append(current)
                current = ""
            chunks.append(sentence[:cut])
            sentence = sentence[cut:].strip()
        if current and len(current) + 1 + len(sentence) > max_chars:
            chunks.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


def record_text(verse: str, commentary: str) -> str:
    """The text of a record that gets chunked. Indexing and serving must agree on it."""
    return f"{verse}\n{commentary}".strip()


def best_match(chunks: List[str], terms: List[str]) -> int:
    """Index of the chunk mentioning the most terms; for hits found by keyword alone."""
    scores = [sum(t.lower() in c.lower() for t in terms) for c in chunks]
    return scores.index(max(scores))


def window(chunks: List[str], index: int, budget: int) -> str:
    """The matched chunk plus following, then preceding, neighbours that fit."""
    first, last = index, index
    size = len(chunks[index])
    grew = True
    while grew:
        grew = False
        if last + 1 < len(chunks) and size + 1 + len(chunks[last + 1]) <= budget:
            last += 1
            size += 1 + len(chunks[last])
            grew = True
        if first > 0 and size + 1 + len(chunks[first - 1]) <= budget:
            first -= 1
            size += 1 + len(chunks[first])
            grew = True
    return " ".join(chunks[first : last + 1])

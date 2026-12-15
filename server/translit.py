"""
Offline Hinglish (romanized Hindi) -> Devanagari, standard library only.

Every Devanagari word in the corpus is stored under a rough romanized key. A typed
word is normalized the same way and looked up, so the result is always a word the
books actually use. The most frequent match wins.
"""

import re
import sqlite3
import unicodedata
from collections import Counter
from typing import Dict, Iterable, List, Tuple

DEVA_WORD_RE = re.compile(r"[ऀ-ॣॱ-ॿ]+")
TOKEN_RE = re.compile(r"[ऀ-ॿA-Za-z0-9]+")

CONSONANTS = dict(
    zip(
        "कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसह",
        "k kh g gh n ch chh j jh n t th d dh n t th d dh n p ph b bh m y r l v sh sh s h".split(),
    )
)
VOWELS = dict(zip("अआइईउऊऋएऐओऔऑ", "a aa i ii u uu ri e ai o au o".split()))
MATRAS = dict(zip("ािीुूृेैोौॉ", "aa i ii u uu ri e ai o au o".split()))
VIRAMA, NUKTA = "्", "़"

# Short, very frequent words whose spelling a key cannot settle.
FUNCTION_WORDS = {
    "kya": "क्या", "hai": "है", "hain": "हैं", "ka": "का", "ki": "की", "ke": "के",
    "ko": "को", "se": "से", "me": "में", "mein": "में", "main": "मैं", "par": "पर",
    "pe": "पर", "aur": "और", "ya": "या", "bhi": "भी", "to": "तो", "ho": "हो",
    "hi": "ही", "na": "न", "ne": "ने", "nahi": "नहीं", "nahin": "नहीं", "kyun": "क्यों",
    "kyon": "क्यों", "kyu": "क्यों", "kaise": "कैसे", "kaisa": "कैसा", "kaisi": "कैसी",
    "kaun": "कौन", "kab": "कब", "kahan": "कहाँ", "kitna": "कितना", "kitne": "कितने",
    "jo": "जो", "so": "सो", "wo": "वह", "woh": "वह", "vah": "वह", "ye": "यह",
    "yeh": "यह", "yah": "यह", "tha": "था", "thi": "थी", "kuch": "कुछ", "liye": "लिए",
    "hum": "हम", "koi": "कोई", "kare": "करे", "karein": "करें", "hota": "होता",
    "hoti": "होती", "hote": "होते", "hoga": "होगा", "sa": "सा", "si": "सी",
}
# Words that mark a query as Hinglish or English. Ambiguous ones (to, me, so, par,
# hi, ho, main, the) are left out of both.
HINDI_MARKERS = set(FUNCTION_WORDS) - {"to", "me", "so", "par", "pe", "hi", "ho", "main", "na", "ne", "ya"}
ENGLISH_MARKERS = {
    "the", "is", "are", "was", "of", "what", "how", "why", "who", "when", "where",
    "does", "do", "did", "can", "will", "and", "with", "about", "should", "which",
    "there", "be", "it", "my", "i", "in", "a", "an",
}


def _units(word: str) -> List[Tuple[str, str]]:
    """Split a Devanagari word into (consonant, vowel) units; 'A' marks an inherent vowel."""
    word = unicodedata.normalize("NFD", word).replace(NUKTA, "")
    units: List[Tuple[str, str]] = []
    i = 0
    while i < len(word):
        ch = word[i]
        if word[i : i + 3] == "ज" + VIRAMA + "ञ":
            units.append(("gy", "A"))
            i += 3
            continue
        if ch in CONSONANTS:
            units.append((CONSONANTS[ch], "A"))
        elif ch in VOWELS:
            units.append(("", VOWELS[ch]))
        elif units and ch in MATRAS:
            units[-1] = (units[-1][0], MATRAS[ch])
        elif units and ch == VIRAMA:
            units[-1] = (units[-1][0], "")
        elif ch in "ंँ":
            units.append(("n", ""))
        i += 1
    return units


def romanize(word: str) -> str:
    """Romanize the way Hinglish is usually typed, dropping silent inherent vowels."""
    units = _units(word)
    last = len(units) - 1
    for i in range(last, 0, -1):
        cons, vowel = units[i]
        if vowel != "A":
            continue
        # Word-final "a" is silent (shabd); so is a medial one before a
        # consonant that carries its own vowel (samajhna).
        medial = i < last and units[i - 1][1] != "" and units[i + 1][0] != "" and units[i + 1][1] != ""
        # ...but heard after a cluster ending in r, y or v (samudra, satya).
        final = i == last and not (units[i - 1][1] == "" and units[i - 1][0] != "n" and cons in "ryv")
        if final or medial:
            units[i] = (cons, "")
    return "".join(c + ("a" if v == "A" else v) for c, v in units)


def strict_key(latin: str) -> str:
    """Unify spellings that sound alike, keeping long and short vowels apart."""
    s = latin.lower()
    for old, new in (("ph", "f"), ("w", "v"), ("z", "j"), ("q", "k"), ("x", "ksh"),
                     ("chh", "ch"), ("chch", "cch"), ("ee", "ii"), ("oo", "uu")):
        s = s.replace(old, new)
    s = re.sub(r"ein$", "en", s)
    return re.sub(r"m(?=[bp])", "n", s)


def loose_key(latin: str) -> str:
    """Also ignore vowel length, doubled consonants, s/sh and eh/ah (kehte = kahte)."""
    s = strict_key(latin).replace("sh", "s").replace("cch", "ch")
    return re.sub(r"(.)\1+", r"\1", s).replace("eh", "ah")


def skeleton_key(latin: str) -> str:
    """Last resort: ignore every "a" after the first letter (santmat / santamat)."""
    s = loose_key(latin)
    return s[:1] + s[1:].replace("a", "")


def build_table(conn: sqlite3.Connection, texts: Iterable[str]) -> int:
    """(Re)create the `translit` lookup table from corpus text; return its size."""
    freq: Counter = Counter()
    for text in texts:
        freq.update(DEVA_WORD_RE.findall(unicodedata.normalize("NFC", text or "")))
    conn.execute("DROP TABLE IF EXISTS translit")
    conn.execute("CREATE TABLE translit (loose TEXT, strict TEXT, skeleton TEXT, word TEXT, freq INTEGER)")
    rows = []
    for word, count in freq.items():
        # A word seen once is more often an extraction error than real vocabulary.
        if count < 2:
            continue
        latin = romanize(word)
        if latin:
            rows.append((loose_key(latin), strict_key(latin), skeleton_key(latin), word, count))
    conn.executemany("INSERT INTO translit VALUES (?,?,?,?,?)", rows)
    conn.execute("CREATE INDEX idx_translit_loose ON translit(loose)")
    conn.execute("CREATE INDEX idx_translit_skeleton ON translit(skeleton)")
    return len(rows)


def candidates(conn: sqlite3.Connection, token: str, limit: int = 2) -> List[str]:
    """Corpus words for a romanized token, best first."""
    strict = strict_key(token)
    loose = loose_key(token)
    rows = conn.execute(
        "SELECT word, strict, freq FROM translit WHERE loose = ?", (loose,)
    ).fetchall()
    rows.sort(key=lambda r: (r[1] != strict, -r[2]))
    exact = [r for r in rows if r[1] == strict]
    # An exact spelling wins unless it is far rarer than a near one.
    if exact and rows and max(r[2] for r in rows) > 20 * max(r[2] for r in exact):
        rows.sort(key=lambda r: -r[2])
    return [r[0] for r in rows[:limit]]


def _lookup(conn: sqlite3.Connection, token: str) -> List[str]:
    if token in FUNCTION_WORDS:
        return [FUNCTION_WORDS[token]]
    found = candidates(conn, token)
    if not found and len(token) > 3:
        found = [
            r[0]
            for r in conn.execute(
                "SELECT word FROM translit WHERE skeleton = ? ORDER BY freq DESC LIMIT 2",
                (skeleton_key(token),),
            )
        ]
    return found


def transliterate(conn: sqlite3.Connection, query: str) -> Tuple[str, Dict[str, List[str]]]:
    """
    Return (query in Devanagari, {romanized token: candidate words}).
    English and Devanagari queries, and databases without the table, are unchanged.
    """
    tokens = [t.lower() for t in TOKEN_RE.findall(query) if t.isascii() and t.isalpha()]
    if not tokens or not conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='translit'"
    ).fetchone():
        return query, {}
    hindi = sum(t in HINDI_MARKERS for t in tokens)
    english = sum(t in ENGLISH_MARKERS for t in tokens)
    if english > hindi:
        return query, {}
    found = {t: words for t in tokens if (words := _lookup(conn, t))}
    # With no Hindi function word to go by, convert only if every word is known.
    if not hindi and len(found) < len(set(tokens)):
        return query, {}
    converted = [found[t.lower()][0] if t.lower() in found else t for t in TOKEN_RE.findall(query)]
    return " ".join(converted), found

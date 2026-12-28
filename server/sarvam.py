"""
Voice through Sarvam AI (https://docs.sarvam.ai): Saaras turns a spoken question
into text, Bulbul reads a passage aloud. Off unless SARVAM_API_KEY is set.

Uses urllib rather than the sarvamai SDK so the phone needs no installed packages.
"""

import json
import os
import re
import urllib.error
import urllib.request
import uuid

API = "https://api.sarvam.ai"
VOICE = "ratan_hi_devotional"
MAX_AUDIO = 4 * 1024 * 1024  # Saaras takes up to 30 seconds; a browser records that in well under 1 MB.
MAX_TEXT = 1500  # characters; the page sends longer passages in parts
AUDIO_TYPES = {"audio/webm", "audio/ogg", "audio/mp4", "audio/mpeg", "audio/wav"}

# Words from the books that ordinary speech recognition splits or replaces
# ("नाद अनुसंधान", "दृष्टियों"). Saaras accepts up to 50 such hints.
KEYTERMS = (
    "नादानुसंधान दृष्टियोग विन्दु बिन्दु मानस जप सुषुम्ना इड़ा पिंगला सद्गुरु सत्संग संतमत मेँहीँ "
    "सन्तसेवी परमहंस कुप्पाघाट अनाहत अनहद सारशब्द निर्गुण सगुण ब्रह्मज्योति ब्रह्मनाद आज्ञाचक्र "
    "त्रिकुटी प्रत्याहार प्राणायाम हठयोग अपवर्ग जीवात्मा अन्तर्मुख अंतर्नाद शम दम दादू तुरीय कैवल्य आवागमन"
).split()


class SpeechError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


def ready() -> bool:
    return bool(os.environ.get("SARVAM_API_KEY"))


def _post(path: str, data: bytes, content_type: str):
    if not ready():
        raise SpeechError(503, "Voice is off: the server has no SARVAM_API_KEY.")
    req = urllib.request.Request(
        API + path, data, {"Content-Type": content_type, "api-subscription-key": os.environ["SARVAM_API_KEY"]}
    )
    try:
        return urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as exc:
        print(f"[WARN] Sarvam {path}: {exc.code} {exc.read(300)!r}")
        raise SpeechError(502, {
            402: "The Sarvam account has no credits left.",
            403: "Sarvam did not accept the server's key.",
            429: "Sarvam is busy. Try again in a moment.",
        }.get(exc.code, "Sarvam could not process this. Try again.")) from exc
    except OSError as exc:
        print(f"[WARN] Sarvam {path}: {exc}")
        raise SpeechError(502, "Could not reach Sarvam. Check the server's internet connection.") from exc


def transcribe(audio: bytes, content_type: str) -> str:
    mime = content_type.split(";")[0].strip().lower()
    if mime not in AUDIO_TYPES:
        raise SpeechError(415, "This is not a sound recording Tattva can read.")
    if len(audio) > MAX_AUDIO:
        raise SpeechError(413, "The recording is too long. Keep the question under 30 seconds.")
    boundary = uuid.uuid4().hex
    fields = {
        "model": "saaras:v4",
        "mode": "transcribe",
        "language_code": "unknown",
        "keyterms": json.dumps(KEYTERMS, ensure_ascii=False),
    }
    body = "".join(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n' for k, v in fields.items()
    ) + (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="question.{mime[6:]}"\r\n'
        f"Content-Type: {mime}\r\n\r\n"
    )
    with _post(
        "/speech-to-text", body.encode() + audio + f"\r\n--{boundary}--\r\n".encode(),
        f"multipart/form-data; boundary={boundary}",
    ) as res:
        text = json.load(res)["transcript"].strip()
    if not text:
        raise SpeechError(422, "No words were heard. Hold the phone closer and ask again.")
    return text


def speakable(text: str) -> str:
    """The text without reference marks and verse numbers, which should not be read out."""
    text = re.sub(r"\[\d{1,2}\]", "", text)
    return re.sub(r"[।॥]{1,2}\s*[\d०-९]+\s*[।॥]{1,2}", "।", text).strip()


def speak(text: str):
    """An open MP3 stream of the text being read; the caller closes it."""
    text = speakable(text)
    if not text:
        raise SpeechError(400, "There is nothing to read.")
    if len(text) > MAX_TEXT:
        raise SpeechError(413, "This text is too long to read in one go.")
    return _post("/text-to-speech/stream", json.dumps({
        "text": text,
        "language_code": "hi-IN" if re.search(r"[\u0900-\u097f]", text) else "en-IN",
        "model": "bulbul:v4-flash",
        "speaker": VOICE,
        "output_audio_bitrate": "64k",
    }).encode(), "application/json")

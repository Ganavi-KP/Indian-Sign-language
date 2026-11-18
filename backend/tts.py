"""Thread-safe, non-blocking-friendly text-to-speech file generation."""

from pathlib import Path
import os
import threading
import uuid

from gtts import gTTS


AUDIO_DIR = Path(__file__).resolve().parent

_locks = {}
_locks_guard = threading.Lock()
_generated = {}


def _get_lock(filename):
    with _locks_guard:
        return _locks.setdefault(filename, threading.Lock())


def text_to_speech(text, language="en", force=False):
    """Write cached speech atomically; callers can run this in a worker."""
    if language == "en":
        filename = "english.mp3"
    elif language == "kn":
        filename = "kannada.mp3"
    elif language == "hi":
        filename = "hindi.mp3"
    else:
        filename = "speech.mp3"

    output_path = AUDIO_DIR / filename
    cache_key = (str(output_path), str(text), language)
    lock = _get_lock(str(output_path))

    with lock:
        if (
            not force
            and _generated.get(str(output_path)) == cache_key
            and output_path.exists()
        ):
            return str(output_path)

        temporary_path = AUDIO_DIR / (
            f".{output_path.stem}.{uuid.uuid4().hex}.tmp.mp3"
        )
        try:
            gTTS(text=str(text), lang=language, slow=False).save(
                str(temporary_path)
            )
            os.replace(temporary_path, output_path)
            _generated[str(output_path)] = cache_key
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

    return str(output_path)

"""Settings, all from the environment (deploy/services-host/.env.example explains them)."""
import os


def number(name: str, default: float) -> float:
    return float(os.environ.get(name) or default)


KEYS_FILE = os.environ.get("KEYS_FILE", "/data/keys.json")
WORKER_TOKEN = os.environ.get("WORKER_TOKEN", "")

MODEL_ID = "cohere-transcribe-2.0"
MODEL_ALIASES = {"whisper-1", MODEL_ID, "CohereLabs/cohere-transcribe-2.0"}
LANGUAGES = {"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}

MAX_UPLOAD_BYTES = int(number("MAX_UPLOAD_MB", 100) * 2**20)
MAX_AUDIO_SECONDS = number("MAX_AUDIO_MINUTES", 120) * 60
MAX_QUEUED_SECONDS = number("MAX_QUEUED_MINUTES", 360) * 60
"""Audio of files waiting for a card: beyond it new files are refused (429)."""
MAX_LIVE_SESSIONS = int(number("MAX_LIVE_SESSIONS", 40))
MAX_SESSION_SECONDS = number("MAX_SESSION_MINUTES", 120) * 60

MAX_BATCH_CLIPS = int(number("MAX_BATCH_CLIPS", 16))
MAX_BATCH_SECONDS = number("MAX_BATCH_SECONDS", 240)
"""Of padded audio: clips times the longest of them. It bounds a worker's memory (README, Shards)."""
LIVE_BATCH_SECONDS, FILES_BESIDE_LIVE_SECONDS = number("LIVE_BATCH_SECONDS", 120), 60.0
"""Smaller batches, so that nobody who is speaking waits long for the card: those of live speech, and
those of files while somebody speaks."""
BATCH_TIMEOUT = number("BATCH_TIMEOUT", 120)
NO_WORKER_TIMEOUT = number("NO_WORKER_TIMEOUT", 300)
"""How long a request waits when no worker is connected at all."""

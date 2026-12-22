"""Settings, all from the environment (deploy/services-host/.env.example explains them)."""
import os
from dataclasses import dataclass
from pathlib import Path


def number(name: str, default: float) -> float:
    return float(os.environ.get(name) or default)


KEYS_FILE = os.environ.get("KEYS_FILE", "/data/keys.json")
WORKER_TOKEN = os.environ.get("WORKER_TOKEN", "")



@dataclass(frozen=True)
class Model:
    """A model has its own queue, its own jobs and its own Python environment on the cluster."""
    id: str
    aliases: tuple[str, ...]
    owner: str
    languages: frozenset[str]
    min_workers: int            # always on; 0: started by the first request
    shards: int


DEFAULT_MODEL = "cohere-transcribe-2.0"
MODELS = {model.id: model for model in [        # in order of precedence for the cards
    Model(DEFAULT_MODEL, ("whisper-1",), "cohere",
          frozenset("ar de el en es fr it ja ko nl pl pt vi zh".split()), 1, int(number("COHERE_SHARDS", 6))),
]}
MODEL_NAMES = {name: model for model in MODELS.values() for name in (model.id, *model.aliases)}

DATA = Path(KEYS_FILE).parent
PAUSED = DATA / "paused"
"""While this file is there no worker runs (python -m gateway.control pause)."""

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
BATCH_TIMEOUT = number("BATCH_TIMEOUT", 60)
"""A worker that takes longer hangs: its job is cancelled. The largest batch takes about 10 seconds."""
CLIENT_CLIPS = int(number("CLIENT_CLIPS", 32))
"""Pieces of one client's files on the cards at the same time."""
NO_WORKER_TIMEOUT = number("NO_WORKER_TIMEOUT", 300)
"""How long a request waits when no worker is connected at all."""

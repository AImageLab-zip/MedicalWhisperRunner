"""One API key per client, revocable. Only hashes are kept.

    python -m gateway.keys add <client>       prints the new key, once
    python -m gateway.keys revoke <client>
    python -m gateway.keys list

A running gateway sees changes at once."""
import hashlib
import json
import os
import secrets
import sys
import time
from pathlib import Path

from . import config


def digest(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


class Keys:
    def __init__(self, path: str | None = None) -> None:
        self.path = Path(path or config.KEYS_FILE)
        self.stamp = None
        self.clients: dict[str, dict] = {}
        self.secrets: dict[str, tuple[str, float, dict]] = {}

    def load(self) -> None:
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            self.stamp, self.clients = None, {}
            return
        if (stat.st_mtime_ns, stat.st_ino) != self.stamp:
            self.clients = json.loads(self.path.read_text())
            self.stamp = (stat.st_mtime_ns, stat.st_ino)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.path.with_suffix(".partial")
        with open(os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as file:
            json.dump(self.clients, file, indent=1)
        partial.replace(self.path)

    def client(self, key: str) -> str | None:
        """The client a key belongs to."""
        self.load()
        wanted = digest(key)
        return next((name for name, entry in self.clients.items()
                     if secrets.compare_digest(entry["sha256"], wanted)), None)

    # --- short-lived keys for browsers (POST /v1/realtime/client_secrets) ---

    def create_secret(self, client: str, seconds: float, session: dict) -> tuple[str, int]:
        now = time.time()
        self.secrets = {k: v for k, v in self.secrets.items() if v[1] > now}
        value = "ek_" + secrets.token_urlsafe(32)
        self.secrets[digest(value)] = (client, now + seconds, session)
        return value, int(now + seconds)

    def secret(self, value: str) -> tuple[str, dict] | None:
        """The client and session settings of a short-lived key, unless it expired or the client was revoked."""
        found = self.secrets.get(digest(value))
        self.load()
        if found is None or found[1] < time.time() or found[0] not in self.clients:
            return None
        return found[0], found[2]


def main() -> None:
    keys = Keys()
    keys.load()
    match sys.argv[1:]:
        case ["add", client]:
            if client in keys.clients:
                sys.exit(f"{client} already has a key: revoke it first")
            key = "sk-" + secrets.token_urlsafe(36)
            keys.clients[client] = {"sha256": digest(key), "created": int(time.time())}
            keys.save()
            print(key)
        case ["revoke", client]:
            if keys.clients.pop(client, None) is None:
                sys.exit(f"no key for {client}")
            keys.save()
        case ["list"]:
            for client, entry in keys.clients.items():
                print(client, time.strftime("%Y-%m-%d", time.localtime(entry["created"])))
        case _:
            sys.exit(__doc__)


if __name__ == "__main__":
    main()

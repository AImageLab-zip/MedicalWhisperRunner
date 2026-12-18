# Connecting a remote backend to Live Whisper

This is for a service (not a browser) that wants to stream audio to the
transcription API programmatically — e.g. a backend that already has PCM audio
from some other source and wants live/final transcripts back.

Two HTTP(S)/WS(S) endpoints matter here, both served by `server.py`:

| Endpoint | Port (`.env` var) | Purpose | Auth |
|---|---|---|---|
| `wss://<host>:<port>/ws` | `API_PORT` (default `8000`) | The actual transcription WebSocket. | `?token=` required |
| `https://<host>:<port>/load` | `STATUS_PORT` / `WHISPER_STATUS_PORT` (default `8001`) | Current load, for picking between instances. | none |

`webserver.py` (the static page on `WEB_PORT`) is irrelevant here — that's only
the browser mic demo, not part of this API.

`/load` is actually registered on **both** ports — the main `API_PORT` (alongside
`/ws`) and the separate `STATUS_PORT`. If you only need to poll load from the same
place you already connect for `/ws`, you don't need to open `STATUS_PORT` at all;
it exists so status can be checked from somewhere that only has network access to
that port, not `/ws` itself (e.g. a firewall rule that exposes status but not the
GPU-consuming endpoint).

### The lab instance

`https://whisper.ing.unimore.it` is one hostname on the standard port, with a
certificate browsers and clients already trust (skip section 3):

```
wss://whisper.ing.unimore.it/ws?token=<WHISPER_API_TOKEN>&lang=it
https://whisper.ing.unimore.it/load
```

The model runs in a job on the lab cluster that is restarted when it dies.
While it is not ready, `/load` answers `503` and `/ws` closes with code `1013`
right after the handshake: wait and retry, for up to a couple of minutes.

## 1. Authentication

`/ws` requires the shared-secret token from `.env`'s `WHISPER_API_TOKEN`, passed
as a query parameter:

```
wss://<host>:8000/ws?token=<WHISPER_API_TOKEN>&lang=it
```

A missing or wrong token gets the handshake closed with WebSocket close code `1008`
— no partial accept-then-drop.

## 2. Audio protocol

- Send **raw 16kHz mono PCM16** (signed 16-bit little-endian) as binary WebSocket
  frames. There's no framing/header — just send chunks of samples as you produce
  them (e.g. every 4096 samples). Resample to 16kHz on your end first; the server
  does not resample.
- `lang` query param: one of `it` (default), `en`, `es`, `fr`, `de`. Fixed for the
  whole connection — no auto-detect, no mid-stream change.
- The server sends back JSON text frames as it works:
  - `{"type": "partial", "text": "..."}` — rolling re-transcription of the trailing
    ~8s window, sent roughly every 1.5s of audio.
  - `{"type": "final", "text": "..."}` — committed once ~1.2s of silence is
    detected; `text` is the full committed transcript so far (not just the new
    part).
- The connection is stateful per-socket — just keep sending audio and reading
  messages until you're done, then close it.

## 3. TLS

The server uses a self-signed cert (see main README's "TLS" section). A backend
client needs to either trust it explicitly (pin the cert / add its CA) or disable
verification — don't disable verification if this crosses an untrusted network,
since the token also travels over this connection.

## 4. Example: Python client

```python
import asyncio
import ssl

import numpy as np
import websockets

API_HOST = "whisper.example.internal"
API_PORT = 8000
TOKEN = "paste-WHISPER_API_TOKEN-here"
LANG = "it"

# Self-signed cert: either point this at the actual cert file (recommended)...
ssl_ctx = ssl.create_default_context(cafile="certs/cert.pem")
# ...or, only on a trusted network, skip verification entirely:
# ssl_ctx = ssl.create_default_context()
# ssl_ctx.check_hostname = False
# ssl_ctx.verify_mode = ssl.CERT_NONE


async def transcribe_stream(pcm16_chunks):
    """pcm16_chunks: an async iterator yielding numpy int16 arrays (16kHz mono)."""
    url = f"wss://{API_HOST}:{API_PORT}/ws?token={TOKEN}&lang={LANG}"
    async with websockets.connect(url, ssl=ssl_ctx) as ws:

        async def send_audio():
            async for chunk in pcm16_chunks:
                await ws.send(chunk.astype(np.int16).tobytes())
            # No explicit "end" message — just stop sending and close when done.

        async def recv_transcripts():
            async for message in ws:
                # message is a JSON string: {"type": "partial"|"final", "text": "..."}
                print(message)

        await asyncio.gather(send_audio(), recv_transcripts())


asyncio.run(transcribe_stream(your_audio_source()))
```

If the token is wrong, `websockets.connect` will raise (or the connection closes
immediately with code 1008) before any audio is sent — check for that rather than
assuming the handshake succeeding means you're authenticated.

## 5. Checking load without connecting

```bash
curl -s https://whisper.example.internal:8001/load
```

```json
{
  "active_connections": 3,
  "active_transcriptions": 2,
  "transcribe_capacity": 24,
  "load_ratio": 0.083
}
```

- `active_connections` — open `/ws` sessions right now.
- `active_transcriptions` — `transcribe()` calls actually running on the GPU(s)
  right now (usually smaller than `active_connections`, since most connections are
  idle-waiting between transcription passes).
- `transcribe_capacity` — `WHISPER_NUM_WORKERS × (GPUs in WHISPER_DEVICE_INDEX)`,
  i.e. how many concurrent `transcribe()` calls this instance can run before they
  start queuing.
- `load_ratio` — `active_transcriptions / transcribe_capacity`. The single number
  to compare across instances when picking one.

## 6. Managing multiple endpoints: pick the least-loaded one

If you're running more than one instance of this server (e.g. one per box, or one
per GPU group), query `/load` on every candidate first and connect to whichever is
least loaded:

```python
import asyncio
import httpx

CANDIDATES = [
    {"host": "whisper-1.internal", "api_port": 8000, "status_port": 8001},
    {"host": "whisper-2.internal", "api_port": 8000, "status_port": 8001},
    {"host": "whisper-3.internal", "api_port": 9097, "status_port": 9099},
]


async def pick_least_loaded(candidates, timeout=2.0):
    async def check(c):
        url = f"https://{c['host']}:{c['status_port']}/load"
        try:
            async with httpx.AsyncClient(verify=False, timeout=timeout) as client:
                resp = await client.get(url)
                resp.raise_for_status()
                return c, resp.json()["load_ratio"]
        except Exception:
            return c, None  # unreachable / errored — treat as unusable, not "idle"

    results = await asyncio.gather(*(check(c) for c in candidates))
    usable = [(c, ratio) for c, ratio in results if ratio is not None]
    if not usable:
        raise RuntimeError("no whisper instance reachable")
    return min(usable, key=lambda pair: pair[1])[0]


async def main():
    endpoint = await pick_least_loaded(CANDIDATES)
    url = f"wss://{endpoint['host']}:{endpoint['api_port']}/ws?token=...&lang=it"
    # ... connect with the Python client example above, using this url ...


asyncio.run(main())
```

Notes on this pattern:

- **Unreachable is not the same as idle.** A candidate that errors or times out on
  `/load` is excluded, not treated as `load_ratio=0` — otherwise a downed instance
  looks like the best choice.
- **Race window.** Load can change between the `/load` check and actually opening
  `/ws` (someone else's connection can land first). This is a best-effort pick, not
  a reservation — there's no locking/queueing in the server. For most workloads the
  race window is small enough not to matter; if you need a hard guarantee, that
  needs a separate coordination layer (not something this server provides).
- **`load_ratio` can exceed 1.0.** Capacity is a soft target, not an enforced cap —
  the server accepts connections beyond `transcribe_capacity`, they just start
  queuing for GPU time. Treat values notably above 1.0 as "avoid if there's any
  other option," not necessarily "down."
- **Re-poll periodically**, not just once at startup, if this process holds
  long-lived connections and opens new ones over time — load shifts as other
  clients connect/disconnect.

# MedicalWhisperRunner

Speech to text behind **OpenAI's API**, on the lab's own machines: any program or library that talks to
OpenAI's transcription works by changing its base URL and key. The model is
[Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (Apache-2.0), used as published,
in its `clean` mode for dictation (no "uh", no repeated words).

**Audio and text are never stored or logged.** They exist only in the memory of the gateway and of the worker
that transcribes them.

```python
from openai import OpenAI

client = OpenAI(base_url="https://whisper.example.org/v1", api_key="sk-…")
with open("note.m4a", "rb") as audio:
    print(client.audio.transcriptions.create(model="whisper-1", file=audio, language="it").text)
```

## The API

| | |
|---|---|
| `POST /v1/audio/transcriptions` | `json`, `text`, `srt`, `vtt`, `verbose_json` (with `timestamp_granularities` `word`, `segment`); `stream=true` sends events as the text comes |
| `WS /v1/realtime?intent=transcription` | live speech, with OpenAI's Realtime events: 16-bit PCM at 24 kHz, `server_vad` turns or manual commits (`turn_detection: null`) |
| `POST /v1/realtime/client_secrets` | a key of 10 seconds to 2 hours, for live sessions from a browser |
| `GET /v1/models` | `cohere-transcribe-2.0` and its alias `whisper-1` |
| `GET /healthz` | 200 while a worker is connected, 503 otherwise; the only one that needs no key |

Every request sends `Authorization: Bearer <key>`; browsers, which cannot, pass the short-lived key as the
WebSocket subprotocol `openai-insecure-api-key.<key>`, beside `realtime`. Errors have OpenAI's format.

**Languages:** Arabic, Chinese, Dutch, English, French, German, Greek, Italian, Japanese, Korean, Polish,
Portuguese, Spanish, Vietnamese (`language`: `it`, `en`…). Without `language` the model tells by itself, less
surely under 4 seconds of speech: set it when you know it.

**Live text.** A `delta` only ever adds text: a word goes out once two passes in a row agree on it. The
`completed` event has the final text, which can correct the deltas: replace them with it.

```python
async with AsyncOpenAI(base_url=…, api_key=…).realtime.connect(
        model="whisper-1", extra_query={"intent": "transcription"}) as live:
    await live.session.update(session={"type": "transcription", "audio": {"input": {
        "transcription": {"model": "whisper-1", "language": "it"}}}})
    # live.input_audio_buffer.append(audio=<base64 PCM>), and read the events from `live`
```

**Differences from OpenAI**

- `prompt` and `temperature` are accepted and ignored: the model takes neither.
- `keywords`, speaker labels (`diarized_json`, `known_speaker_*`), `logprobs` and `semantic_vad` are refused with
  a clear error. There is no `/v1/audio/translations`.
- `verbose_json` says `"language": "unknown"` when the request did not set it, and the segments' figures the
  model does not give (`avg_logprob`, `no_speech_prob`…) are constants.
- Several `languages` mean automatic detection among all of the model's.
- Limits: 100 MB and 2 hours for a file, 2 hours for a live session.

## How it works

```
clients ──HTTPS──► gateway (web host, no GPU) ◄──WSS── worker  (Slurm job, a share of a GPU)
                     │  one queue: live first   ◄──WSS── worker  (only while speech waits)
                     └──SSH──► login node: sbatch, squeue
```

- **Gateway** (`gateway/`): decodes the audio, cuts it at pauses into pieces of at most 30 seconds, and hands
  batches of pieces to whichever worker is free. Live speech goes first.
- **Workers** (`worker/`): each is a Slurm job that calls the gateway and opens no port. A batch lost with its
  worker is done again by another: the client only waits longer.
- **Jobs** (`gateway/cluster.py`, `cluster/`): the gateway keeps one worker always there and adds more, up to
  `MAX_WORKERS`, while live speech waits over 2 seconds or files over a minute. Extra ones end after 10 idle
  minutes. Jobs that keep dying are submitted at most 4 times in 15 minutes.

The gateway copies the cluster's part of this repository to the cluster and installs it there: one checkout, on
the web host, is all there is to keep.

## Install

On the web host (Docker, and Traefik on the network `proxy-net`):

```bash
cd deploy/services-host
cp .env.example .env            # and fill it in
mkdir -p ssh data               # ssh/id_ed25519 and ssh/known_hosts for the cluster's login node
docker compose up -d --build
docker logs -f medical-whisper  # the first start installs Python and the model on the cluster: about 6 minutes
```

The cluster's account needs its key in `authorized_keys`, about 12 GB under `CLUSTER_BASE` and a partition with
GPU shards. The nodes need the NVIDIA driver and a way out to the gateway's address, nothing else.

**Keys**, one per client, effective at once. Only hashes are kept, so a key is shown only when it is made:

```bash
docker exec medical-whisper python -m gateway.keys add <client>
docker exec medical-whisper python -m gateway.keys revoke <client>
docker exec medical-whisper python -m gateway.keys list
```

**Update:** `git pull && docker compose up -d --build`. The new gateway starts workers of the new revision, and
the old ones go on until those have taken over.

**Stop:** `docker compose down`; the workers end by themselves after 15 minutes without a gateway, or at once with
`python3 <CLUSTER_BASE>/code/<revision>/cluster/ctl.py stop` on the login node.

## Shards

@SHARDS@

## Develop

```bash
uv sync --group gateway --group dev
uv run --no-sync pytest         # the gateway with the official client; workers and Slurm are stand-ins
```

`tests/measure.py` and `tests/quality.py` run the real model, in a job: `cluster/job.sh python tests/measure.py …`.

## Licences

The model: Apache-2.0 (Cohere). `gateway/silero_vad.onnx`: [Silero VAD](https://github.com/snakers4/silero-vad)
6.2, MIT (`gateway/silero_vad.LICENSE`).

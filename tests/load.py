"""Live speakers together with a long file: how long they wait, and what each worker does.

    python tests/load.py --audio speech.wav --speakers 8 --workers 2          stand-ins with a real card's times
    python tests/load.py --audio speech.wav --speakers 8 --url … --key …      a gateway with real workers

The stand-ins take as long as a GTX 1080 Ti did in tests/measure.py. Prints one JSON line. `final`: from the end
of the speech (after the pause that shows it is over) to its final text."""
import argparse
import asyncio
import base64
import hashlib
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np
import openai
import soxr

from fake_worker import FakeWorker

TIMES = {5: [.34, .38, .56, .92, 1.57], 10: [.52, .70, 1.01, 1.72, 3.04], 30: [1.64, 2.51, 4.24, 7.13, 13.96]}
"""Seconds for 1, 2, 4, 8, 16 clips of 5, 10 and 30 s."""


def duration(clips: int, seconds: float) -> float:
    by_length = [np.interp(np.log2(clips), range(5), TIMES[s]) for s in TIMES]
    return float(np.interp(seconds, list(TIMES), by_length))


class TimedWorker(FakeWorker):
    """Takes its time by the batch it is given."""
    @property
    def delay(self):
        clips = self.batches[-1]
        return duration(len(clips), max(c["samples"] for c in clips) / 16000)

    @delay.setter
    def delay(self, _):
        pass


async def speaker(client, audio: np.ndarray, start: int, seconds: float, finals: list, firsts: list) -> None:
    async with client.realtime.connect(model="whisper-1", extra_query={"intent": "transcription"}) as live:
        await live.session.update(session={"type": "transcription", "audio": {"input": {
            "transcription": {"model": "whisper-1", "language": "it"}}}})
        began, stopped, spoke = {}, {}, False

        async def listen():
            async for event in live:
                now = time.monotonic()
                if event.type == "input_audio_buffer.speech_started":
                    began[event.item_id] = now
                elif event.type == "input_audio_buffer.speech_stopped":
                    stopped[event.item_id] = now
                elif event.type.endswith("transcription.delta") and event.item_id in began:
                    firsts.append(now - began.pop(event.item_id))
                elif event.type.endswith("transcription.completed"):
                    finals.append(now - stopped.pop(event.item_id))
                elif event.type == "error" or event.type.endswith("failed"):
                    raise RuntimeError(event)
        listener = asyncio.create_task(listen())
        step, began_at = 2400, time.monotonic()         # 100 ms
        for i in range(int(seconds * 10)):
            chunk = np.take(audio, range(start + i * step, start + (i + 1) * step), mode="wrap")
            await live.input_audio_buffer.append(audio=base64.b64encode(chunk.tobytes()).decode())
            await asyncio.sleep(max(0, began_at + (i + 1) / 10 - time.monotonic()))
            if listener.done():
                listener.result()
        end = time.monotonic() + 30
        while stopped and time.monotonic() < end:
            await asyncio.sleep(0.1)
        listener.cancel()
        if stopped:
            raise RuntimeError("an utterance never got its text")


def summary(values: list[float]) -> dict:
    return {"n": len(values), "median": round(float(np.median(values)), 2),
            "p95": round(float(np.percentile(values, 95)), 2)} if values else {"n": 0}


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True, help="16 kHz mono WAV of speech with pauses")
    parser.add_argument("--speakers", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=45)
    parser.add_argument("--file-minutes", type=float, default=60)
    parser.add_argument("--url")
    parser.add_argument("--key", default="sk-load")
    parser.add_argument("--token", default="load", help="WORKER_TOKEN of the gateway, for its status")
    args = parser.parse_args()
    with wave.open(args.audio) as file:
        speech = np.frombuffer(file.readframes(file.getnframes()), np.int16)
    server, tasks, folder = None, [], tempfile.TemporaryDirectory()
    if not args.url:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        args.url = f"http://127.0.0.1:{port}"
        keys = Path(folder.name) / "keys.json"
        keys.write_text(json.dumps({"load": {"sha256": hashlib.sha256(args.key.encode()).hexdigest(), "created": 0}}))
        server = subprocess.Popen([sys.executable, "-m", "uvicorn", "gateway.app:app", "--port", str(port),
                                   "--log-level", "warning"], cwd=Path(__file__).parents[1], stderr=subprocess.DEVNULL,
                                  env=os.environ | {"KEYS_FILE": str(keys), "WORKER_TOKEN": args.token})
        for i in range(args.workers):
            worker = TimedWorker(f"ws://127.0.0.1:{port}/internal/worker", args.token)
            worker.info["job"] = f"stand-in {i + 1}"

            async def keep(worker=worker):
                while True:
                    try:
                        await worker.run()
                    except OSError:
                        await asyncio.sleep(0.2)
            tasks.append(asyncio.create_task(keep()))
        await asyncio.sleep(3)

    def status() -> dict:
        request = urllib.request.Request(args.url + "/internal/status", headers={"Authorization": f"Bearer {args.token}"})
        with urllib.request.urlopen(request) as answer:
            return json.load(answer)["models"]["cohere-transcribe-2.0"]["workers"]
    try:
        client = openai.AsyncOpenAI(api_key=args.key, base_url=args.url + "/v1", max_retries=0)
        if args.file_minutes:
            data = io.BytesIO()
            with wave.open(data, "wb") as file:
                file.setnchannels(1), file.setsampwidth(2), file.setframerate(16000)
                file.writeframes(np.resize(speech, int(args.file_minutes * 60 * 16000)).tobytes())
            tasks.append(asyncio.create_task(client.audio.transcriptions.create(
                model="whisper-1", file=("long.wav", data.getvalue()))))
            await asyncio.sleep(3)
        before = {w["job"]: w["audio_seconds"] for w in await asyncio.to_thread(status)}
        live = soxr.resample(speech, 16000, 24000)
        finals, firsts, began = [], [], time.monotonic()
        await asyncio.gather(*(speaker(client, live, i * len(live) // args.speakers, args.seconds, finals, firsts)
                               for i in range(args.speakers)))
        took = time.monotonic() - began
        after = await asyncio.to_thread(status)
        print(json.dumps({"speakers": args.speakers, "workers": len(after), "final": summary(finals),
                          "first_words": summary(firsts), "audio_s_per_s": {
                              w["job"]: round((w["audio_seconds"] - before.get(w["job"], 0)) / took, 1) for w in after}}))
    finally:
        for task in tasks:
            task.cancel()
        if server:
            server.terminate()


asyncio.run(main())

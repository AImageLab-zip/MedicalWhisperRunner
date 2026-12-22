"""One queue in front of every worker. A worker that is free gets the next batch: live speech first,
then files. A batch lost with its worker goes back to the front of the queue."""
import asyncio
import itertools
import json
import struct
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from . import config
from .audio import RATE
from .errors import APIError, unavailable

MAX_ATTEMPTS = 3
FILES_EVERY, FILES_PATIENCE = 4, 60.0
"""Under constant live load, one batch in FILES_EVERY goes to files that waited FILES_PATIENCE seconds."""


def log(message: str) -> None:
    print(f"[gateway] {message}", flush=True)


@dataclass(eq=False)
class Clip:
    samples: np.ndarray
    language: str | None
    words: bool
    live: bool
    done: asyncio.Future
    created: float = field(default_factory=time.monotonic)
    attempts: int = 0

    @property
    def seconds(self) -> float:
        return len(self.samples) / RATE


@dataclass(eq=False)
class Worker:
    ws: object
    info: dict
    batch: list[Clip] | None = None
    reply: asyncio.Future | None = None
    stopping: bool = False
    connected: float = field(default_factory=time.monotonic)
    idle_since: float = field(default_factory=time.monotonic)

    @property
    def job(self) -> str:
        return str(self.info.get("job"))


class Dispatcher:
    def __init__(self) -> None:
        self.live: deque[Clip] = deque()
        self.files: deque[Clip] = deque()
        self.workers: list[Worker] = []
        self.running: set[asyncio.Task] = set()
        self.batches = itertools.count(1)
        self.live_batches = 0
        self.last_live = float("-inf")
        self.last_worker = time.monotonic()
        self.done = {"batches": 0, "clips": 0, "audio_seconds": 0.0, "busy_seconds": 0.0, "retried": 0}

    # --- requests ------------------------------------------------------------

    async def transcribe(self, samples: np.ndarray, language: str | None, *, words: bool = False,
                         live: bool = False) -> dict:
        """{"text", "words"} of one piece of at most 35 s. Cancelling it takes it out of the queue."""
        clip = Clip(samples, language, words, live, asyncio.get_running_loop().create_future())
        queue = self.live if live else self.files
        if live:
            self.last_live = clip.created
        queue.append(clip)
        self.pump()
        try:
            return await clip.done
        finally:
            if clip in queue:
                queue.remove(clip)

    def queued_seconds(self) -> float:
        return sum(c.seconds for c in self.files) + sum(c.seconds for c in self.live)

    def oldest_live(self) -> float:
        return time.monotonic() - self.live[0].created if self.live else 0.0

    # --- batches ---------------------------------------------------------------

    def take(self) -> list[Clip]:
        now = time.monotonic()
        waited = bool(self.files) and now - self.files[0].created > FILES_PATIENCE
        if self.live and not (waited and self.live_batches >= FILES_EVERY - 1):
            queue, budget = self.live, config.LIVE_BATCH_SECONDS
            self.live_batches += 1
        else:
            queue, budget = self.files, config.MAX_BATCH_SECONDS
            if now - self.last_live < 30:
                budget = config.FILES_BESIDE_LIVE_SECONDS
            self.live_batches = 0
        batch: list[Clip] = []
        longest = 0.0
        for clip in list(queue):
            if clip.done.done():        # its client left
                queue.remove(clip)
                continue
            # a clip that was in a lost batch goes alone: if it is what kills workers, it takes no others along
            if batch and (clip.attempts or batch[0].attempts):
                break
            if batch and max(longest, clip.seconds) * (len(batch) + 1) > budget:
                continue
            batch.append(clip)
            longest = max(longest, clip.seconds)
            queue.remove(clip)
            if len(batch) == config.MAX_BATCH_CLIPS:
                break
        return batch

    def pump(self) -> None:
        # the worker that has been free longest first, so that no card stays cold
        for worker in sorted(self.workers, key=lambda w: w.idle_since):
            if not (self.live or self.files):
                return
            if worker.batch is None and not worker.stopping:
                batch = self.take()
                if batch:
                    worker.batch = batch
                    task = asyncio.create_task(self.run(worker, batch))
                    self.running.add(task)
                    task.add_done_callback(self.running.discard)

    async def run(self, worker: Worker, batch: list[Clip]) -> None:
        number = next(self.batches)
        worker.reply = asyncio.get_running_loop().create_future()
        started = time.monotonic()
        try:
            header = json.dumps({"id": number, "clips": [
                {"samples": len(c.samples), "language": c.language, "words": c.words} for c in batch]}).encode()
            await worker.ws.send_bytes(b"".join(
                [struct.pack(">I", len(header)), header, *(c.samples.astype("<i2").tobytes() for c in batch)]))
            reply = await asyncio.wait_for(worker.reply, config.BATCH_TIMEOUT)
            if reply.get("id") != number or "error" in reply:
                raise RuntimeError(reply.get("error", "reply to another batch"))
            for clip, result in zip(batch, reply["results"], strict=True):
                if not clip.done.done():
                    clip.done.set_result(result)
            self.done["batches"] += 1
            self.done["clips"] += len(batch)
            self.done["audio_seconds"] += sum(c.seconds for c in batch)
            self.done["busy_seconds"] += time.monotonic() - started
        except Exception as error:      # the worker died, ran out of memory, or hangs
            log(f"batch of {len(batch)} lost on job {worker.job}: {type(error).__name__}: {error}")
            self.requeue(batch)
            if isinstance(error, TimeoutError):
                self.leave(worker)
                asyncio.create_task(close(worker.ws))
        finally:
            worker.batch = worker.reply = None
            worker.idle_since = time.monotonic()
            self.pump()

    def requeue(self, batch: list[Clip]) -> None:
        self.done["retried"] += len(batch)
        for clip in reversed(batch):
            clip.attempts += 1
            if clip.done.done():
                continue
            if clip.attempts >= MAX_ATTEMPTS:
                clip.done.set_exception(APIError(500, "The transcription failed.", type="server_error"))
            else:
                (self.live if clip.live else self.files).appendleft(clip)

    # --- workers -----------------------------------------------------------------

    def join(self, ws, info: dict) -> Worker:
        worker = Worker(ws, info)
        self.workers.append(worker)
        log(f"worker joined: job {worker.job} on {info.get('node')}, {info.get('gpu')}, revision {info.get('rev')}")
        self.pump()
        return worker

    def leave(self, worker: Worker) -> None:
        if worker not in self.workers:
            return
        self.workers.remove(worker)
        self.last_worker = time.monotonic()
        if worker.reply is not None and not worker.reply.done():
            worker.reply.set_exception(ConnectionError("worker disconnected"))
        log(f"worker left: job {worker.job}")

    async def stop(self, worker: Worker, why: str) -> None:
        """No more work for it: it ends once its batch is done."""
        if not worker.stopping:
            worker.stopping = True
            log(f"stopping job {worker.job}: {why}")
            await worker.ws.send_text(json.dumps({"type": "stop"}))

    async def watch(self) -> None:
        """Fails what has waited too long with no worker at all."""
        while True:
            await asyncio.sleep(5)
            if self.workers:
                self.last_worker = time.monotonic()
                continue
            now = time.monotonic()
            for queue in (self.live, self.files):
                for clip in list(queue):
                    if now - max(self.last_worker, clip.created) > config.NO_WORKER_TIMEOUT:
                        queue.remove(clip)
                        if not clip.done.done():
                            clip.done.set_exception(unavailable())


async def close(ws) -> None:
    try:
        await ws.close(1011)
    except Exception:
        pass

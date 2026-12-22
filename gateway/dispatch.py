"""One queue for each model, in front of all its workers. A worker takes the next batch when it is free, so
that a fast card does more and a stuck one holds up nothing. Live speech goes first; files take turns between
clients. A batch lost with its worker goes back to the front."""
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
GATHER = 0.03
"""Seconds a free worker waits for more pieces to come and share its batch."""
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
    client: str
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
    clips: int = 0
    audio_seconds: float = 0.0
    busy_seconds: float = 0.0

    @property
    def job(self) -> str:
        return str(self.info.get("job"))


class Dispatcher:
    def __init__(self, model: config.Model) -> None:
        self.model = model
        self.live: deque[Clip] = deque()
        self.files: dict[str, deque[Clip]] = {}     # by client; the first is the next to be served
        self.workers: list[Worker] = []
        self.hung: set[str] = set()                 # jobs to cancel
        self.running: set[asyncio.Task] = set()
        self.numbers = itertools.count(1)
        self.live_batches = 0
        self.last_live = self.last_request = float("-inf")
        self.last_worker = time.monotonic()
        self.retried = 0
        self.paused = False
        self.why_none = ""          # what the cluster says while there is no worker

    # --- requests ------------------------------------------------------------

    async def transcribe(self, samples: np.ndarray, language: str | None, *, words: bool = False,
                         live: bool = False, client: str = "") -> dict:
        """{"text", "words"} of one piece of at most 35 s. Cancelling it takes it out of the queue."""
        if self.paused:
            raise unavailable("The transcription service is paused for maintenance.")
        clip = Clip(samples, language, words, live, client, asyncio.get_running_loop().create_future())
        self.last_request = clip.created
        if live:
            self.last_live = clip.created
        self.put(clip)
        asyncio.get_running_loop().call_later(GATHER, self.pump)
        try:
            return await clip.done
        finally:
            self.remove(clip)

    def put(self, clip: Clip, first: bool = False) -> None:
        queue = self.live if clip.live else self.files.setdefault(clip.client, deque())
        queue.appendleft(clip) if first else queue.append(clip)

    def remove(self, clip: Clip) -> None:
        queue = self.live if clip.live else self.files.get(clip.client, ())
        if clip in queue:
            queue.remove(clip)
        if not clip.live and not queue:
            self.files.pop(clip.client, None)

    def waiting_files(self) -> list[Clip]:
        return [clip for queue in self.files.values() for clip in queue]

    def queued_seconds(self) -> float:
        return sum(c.seconds for c in self.waiting_files()) + sum(c.seconds for c in self.live)

    def speed(self) -> float:
        """Seconds of audio a worker does in one, from what those here have done."""
        busy = sum(w.busy_seconds for w in self.workers)
        return sum(w.audio_seconds for w in self.workers) / busy if busy > 10 else 25.0

    def expected_wait(self) -> tuple[float, float]:
        """Estimated seconds to empty the live queue, and the files' too."""
        capacity = self.speed() * max(1, len(self.workers))
        live = sum(c.seconds for c in self.live) / capacity
        if self.live:
            live = max(live, time.monotonic() - self.live[0].created)
        return live, self.queued_seconds() / capacity

    # --- batches ---------------------------------------------------------------

    def candidates(self) -> tuple[list[Clip], float]:
        """The clips that may go now, in order, and the most audio of a batch."""
        now = time.monotonic()
        on_cards: dict[str, int] = {}
        for worker in self.workers:
            for clip in worker.batch or ():
                on_cards[clip.client] = on_cards.get(clip.client, 0) + (not clip.live)
        # one of each client in turn, from the one whose turn it is
        rows = [list(queue)[:max(0, config.CLIENT_CLIPS - on_cards.get(client, 0))]
                for client, queue in self.files.items()]
        files = [clip for column in itertools.zip_longest(*rows) for clip in column if clip is not None]
        waited = any(now - clip.created > FILES_PATIENCE for clip in files)
        if self.live and not (waited and self.live_batches >= FILES_EVERY - 1):
            self.live_batches += 1
            return list(self.live), config.LIVE_BATCH_SECONDS
        self.live_batches = 0
        return files, config.FILES_BESIDE_LIVE_SECONDS if now - self.last_live < 30 else config.MAX_BATCH_SECONDS

    def take(self) -> list[Clip]:
        clips, budget = self.candidates()
        batch: list[Clip] = []
        longest = 0.0
        for clip in clips:
            if clip.done.done():        # its client left
                self.remove(clip)
                continue
            if batch:
                # a clip that was in a lost batch goes alone: if it is what kills workers, it takes no others along
                if clip.attempts or batch[0].attempts:
                    continue
                # all are padded to the longest: very different lengths would waste the card
                if max(longest, clip.seconds) * (len(batch) + 1) > budget \
                        or min(longest, clip.seconds) < 0.4 * max(longest, clip.seconds) - 2:
                    continue
            batch.append(clip)
            longest = max(longest, clip.seconds)
            if len(batch) == config.MAX_BATCH_CLIPS:
                break
        for clip in batch:
            self.remove(clip)
        for client in dict.fromkeys(c.client for c in batch if not c.live):     # served: to the end of the line
            if client in self.files:
                self.files[client] = self.files.pop(client)
        return batch

    def pump(self) -> None:
        # the worker that has been free longest first, so that no card stays cold
        for worker in sorted(self.workers, key=lambda w: w.idle_since):
            if worker.batch is None and not worker.stopping and (batch := self.take()):
                worker.batch = batch
                task = asyncio.create_task(self.run(worker, batch))
                self.running.add(task)
                task.add_done_callback(self.running.discard)

    async def run(self, worker: Worker, batch: list[Clip]) -> None:
        number = next(self.numbers)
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
            worker.clips += len(batch)
            worker.audio_seconds += sum(c.seconds for c in batch)
            worker.busy_seconds += time.monotonic() - started
        except Exception as error:      # the worker died, ran out of memory, or hangs
            log(f"batch of {len(batch)} lost on job {worker.job}: {type(error).__name__}: {error}")
            self.requeue(batch)
            if isinstance(error, TimeoutError):
                self.hung.add(worker.job)
                self.leave(worker)
                asyncio.create_task(close(worker.ws))
        finally:
            worker.batch = worker.reply = None
            worker.idle_since = time.monotonic()
            self.pump()

    def requeue(self, batch: list[Clip]) -> None:
        self.retried += len(batch)
        for clip in reversed(batch):
            clip.attempts += 1
            if clip.done.done():
                continue
            if clip.attempts >= MAX_ATTEMPTS:
                clip.done.set_exception(APIError(500, "The transcription failed.", type="server_error"))
            else:
                self.put(clip, first=True)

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
        asyncio.get_running_loop().call_soon(self.pump)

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
            for clip in [*self.live, *self.waiting_files()]:
                if now - max(self.last_worker, clip.created) > config.NO_WORKER_TIMEOUT and not clip.done.done():
                    clip.done.set_exception(unavailable(
                        "No transcription worker is available. Try again shortly." + self.why_none))


async def close(ws) -> None:
    try:
        await ws.close(1011)
    except Exception:
        pass

"""A worker without a model, for the gateway's tests: the text says how many seconds each clip has.
It connects like the real one (worker/main.py) and speaks the same protocol."""
import asyncio
import json
import struct

import websockets


class FakeWorker:
    def __init__(self, url: str, token: str, *, delay: float = 0.02, text=None, die_on: int | None = None) -> None:
        self.url, self.token, self.delay, self.die_on = url, token, delay, die_on
        self.text = text or (lambda samples, n: f"pezzo di {n / 16000:.1f} secondi.")
        self.info = {"job": "fake", "node": "here", "gpu": "none", "rev": "test",
                     "model": "cohere-transcribe-2.0"}
        self.batches: list[list[dict]] = []

    async def run(self) -> None:
        async with websockets.connect(self.url, additional_headers={"Authorization": f"Bearer {self.token}"},
                                      max_size=None) as ws:
            await ws.send(json.dumps(self.info))
            async for message in ws:
                if isinstance(message, str):
                    return
                size, = struct.unpack_from(">I", message)
                header = json.loads(message[4:4 + size])
                self.batches.append(header["clips"])
                if self.die_on == len(self.batches):
                    ws.transport.abort()
                    return
                await asyncio.sleep(self.delay)
                at, results = 4 + size, []
                for clip in header["clips"]:
                    samples = message[at:at + 2 * clip["samples"]]
                    at += 2 * clip["samples"]
                    words = self.text(samples, clip["samples"]).split()
                    step = clip["samples"] / 16000 / max(1, len(words))
                    results.append({"text": " ".join(words), "words": [
                        [w, round(i * step, 2), round((i + 1) * step, 2)] for i, w in enumerate(words)]
                        if clip["words"] else []})
                await ws.send(json.dumps({"id": header["id"], "results": results}))


if __name__ == "__main__":      # as a job of the fake Slurm of test_cluster.py
    import os
    worker = FakeWorker(os.environ["GATEWAY_URL"], os.environ["WORKER_TOKEN"], delay=0.5)
    worker.info |= {"job": os.environ["SLURM_JOB_ID"], "rev": os.environ["WHISPER_REV"]}

    async def forever() -> None:
        while True:
            try:
                await worker.run()
                return              # told to end
            except (OSError, websockets.WebSocketException):
                await asyncio.sleep(0.3)
    asyncio.run(forever())

"""A GPU worker: calls out to the gateway, receives batches, answers with text. It opens no port.

Environment: GATEWAY_URL (wss://…/internal/worker), WORKER_TOKEN, WHISPER_MODEL, WHISPER_REV,
WHISPER_ALLOWED_GPUS, WHISPER_SHARDS. Ends on the gateway's word, on SIGTERM (after its current batch), or after
GATEWAY_LOST seconds without a gateway."""
import argparse
import asyncio
import json
import os
import signal
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import websockets

from .engine import Clip, Engine

GATEWAY_LOST = 900


def log(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def check_card() -> dict:
    """Refuses a card that is not allowed, or that programs outside Slurm have filled."""
    if not torch.cuda.is_available():
        sys.exit("no GPU")
    name = torch.cuda.get_device_name(0)
    allowed = [a.strip() for a in os.environ.get("WHISPER_ALLOWED_GPUS", "").split(",") if a.strip()]
    if allowed and not any(a.lower() in name.lower() for a in allowed):
        sys.exit(f"{name} is not among the allowed cards: {', '.join(allowed)}")
    free, booked = torch.cuda.mem_get_info()[0] / 2**30, float(os.environ.get("WHISPER_SHARDS", 0))
    if free < booked:
        sys.exit(f"{name} has {free:.1f} GiB free, less than the {booked:.0f} booked: other programs use it")
    return {"gpu": name, "gpu_id": str(torch.cuda.get_device_properties(0).uuid)}


def work(engine: Engine, message: bytes) -> str:
    size, = struct.unpack_from(">I", message)
    header = json.loads(message[4:4 + size])
    clips, at = [], 4 + size
    for clip in header["clips"]:
        samples = np.frombuffer(message, "<i2", clip["samples"], at).astype(np.float32) / 32768
        clips.append(Clip(samples, clip["language"], clip["words"]))
        at += 2 * clip["samples"]
    started = time.monotonic()
    try:
        results = engine.transcribe(clips)
    except Exception as error:      # its message could quote the text: only its kind goes out
        torch.cuda.empty_cache()
        return json.dumps({"id": header["id"], "error": type(error).__name__})
    return json.dumps({"id": header["id"], "seconds": round(time.monotonic() - started, 3),
                       "results": [{"text": r.text, "words": r.words} for r in results]})


async def serve(engine: Engine, info: dict) -> None:
    url, token = os.environ["GATEWAY_URL"], os.environ["WORKER_TOKEN"]
    loop, gpu = asyncio.get_running_loop(), ThreadPoolExecutor(1)
    ending = asyncio.Event()
    loop.add_signal_handler(signal.SIGTERM, ending.set)
    seen, delay = time.monotonic(), 1
    while not ending.is_set():
        try:
            async with websockets.connect(url, additional_headers={"Authorization": f"Bearer {token}"},
                                          max_size=2**27, compression=None, open_timeout=15) as ws:
                await ws.send(json.dumps(info))
                log("connected to the gateway")
                delay = 1
                end = asyncio.create_task(ending.wait())
                while True:
                    receive = asyncio.create_task(ws.recv())
                    await asyncio.wait({receive, end}, return_when=asyncio.FIRST_COMPLETED)
                    if not receive.done():      # told to end while idle
                        receive.cancel()
                        await ws.close(1000, "ending")
                        return
                    message = receive.result()
                    seen = time.monotonic()
                    if isinstance(message, str):
                        if json.loads(message).get("type") == "stop":
                            log("the gateway asked to end")
                            return
                        continue
                    await ws.send(await loop.run_in_executor(gpu, work, engine, message))
                    seen = time.monotonic()
        except (OSError, websockets.WebSocketException, TimeoutError) as error:
            if time.monotonic() - seen > GATEWAY_LOST:
                sys.exit("no gateway for too long")
            log(f"no gateway ({type(error).__name__}), again in {delay} s")
            try:
                await asyncio.wait_for(ending.wait(), delay)
            except TimeoutError:
                pass
            delay = min(delay * 2, 30)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    args = parser.parse_args()
    info = check_card()
    log(f"{info['gpu']} on {os.uname().nodename}")
    started = time.monotonic()
    engine = Engine(args.weights)
    log(f"model loaded in {time.monotonic() - started:.0f} s, first call {engine.warm_up():.1f} s")
    info |= {"job": os.environ.get("SLURM_JOB_ID"), "node": os.uname().nodename,
             "rev": os.environ.get("WHISPER_REV"), "model": os.environ.get("WHISPER_MODEL"), "ends": int(os.environ.get("SLURM_JOB_END_TIME") or 0)}
    asyncio.run(serve(engine, info))
    log("ended")


if __name__ == "__main__":
    main()

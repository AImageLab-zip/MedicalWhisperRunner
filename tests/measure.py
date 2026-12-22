"""Memory and speed of the model on one card, for the number of shards and the batch limits.

    job.sh python tests/measure.py <speech.wav> <results.jsonl> [--seconds 5,10,30] [--batches 1,2,4,8,16]

speech.wav: several minutes of 16 kHz mono speech. Each clip of a batch is a different piece of it.
Every line is written as soon as it is measured: a run that dies keeps what it had. Prints no text."""
import argparse
import json
import statistics
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from worker.engine import SAMPLE_RATE, Clip, Engine  # noqa: E402

GIB = 2**30


def card_used() -> int:
    """MiB used on the card by this process and anybody else, as nvidia-smi counts them."""
    free, total = torch.cuda.mem_get_info()
    return (total - free) >> 20


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("speech")
    parser.add_argument("results")
    parser.add_argument("--weights", default=None)
    parser.add_argument("--seconds", default="5,10,30")
    parser.add_argument("--batches", default="1,2,4,8,16")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    import os
    weights = args.weights or os.environ["WHISPER_WEIGHTS"]
    with wave.open(args.speech) as file:
        speech = np.frombuffer(file.readframes(file.getnframes()), "<i2").astype(np.float32) / 32768

    before = card_used()
    started = time.monotonic()
    engine = Engine(weights)
    load = time.monotonic() - started
    warm = engine.warm_up()
    out = open(args.results, "a")

    def write(**row) -> None:
        row = {"gpu": torch.cuda.get_device_name(0), "node": os.uname().nodename,
               "job": os.environ.get("SLURM_JOB_ID"), **row}
        line = json.dumps(row)
        out.write(line + "\n")
        out.flush()
        os.fsync(out.fileno())
        print(line, flush=True)

    write(kind="load", load_s=round(load, 1), first_call_s=round(warm, 1), others_mib=before,
          idle_mib=card_used() - before, weights_gib=round(torch.cuda.memory_allocated() / GIB, 2),
          driver=subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True).stdout.split("\n")[0])

    position = 0

    def pieces(seconds: float, count: int, words: bool) -> list[Clip]:
        nonlocal position
        clips, size = [], int(seconds * SAMPLE_RATE)
        for _ in range(count):
            if position + size > len(speech):
                position = 0
            clips.append(Clip(speech[position:position + size], "it", words))
            position += size
        return clips

    for cudnn, words in ((False, False), (False, True), (True, False)):
        for seconds in map(float, args.seconds.split(",")):
            for batch in map(int, args.batches.split(",")):
                if cudnn and batch not in (1, 8):
                    continue
                engine.cudnn = cudnn
                torch.cuda.reset_peak_memory_stats()
                times = []
                try:
                    for repeat in range(args.repeats):
                        # a new length each time, as in service: this is what cuDNN is slow with
                        clips = pieces(seconds + 0.13 * repeat, batch, words)
                        begun = time.monotonic()
                        engine.transcribe(clips)
                        times.append(time.monotonic() - begun)
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    write(kind="run", cudnn=cudnn, words=words, seconds=seconds, batch=batch, error="out of memory")
                    break
                median = statistics.median(times)
                write(kind="run", cudnn=cudnn, words=words, seconds=seconds, batch=batch,
                      median_s=round(median, 3), max_s=round(max(times), 3),
                      audio_per_s=round(seconds * batch / median, 1),
                      peak_allocated_gib=round(torch.cuda.max_memory_allocated() / GIB, 2),
                      peak_reserved_gib=round(torch.cuda.max_memory_reserved() / GIB, 2),
                      context_mib=card_used() - before - (torch.cuda.memory_reserved() >> 20))


if __name__ == "__main__":
    main()

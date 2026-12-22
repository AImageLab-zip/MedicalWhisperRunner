"""Does batching change the text? Word error rate of the same clips, one at a time and in mixed batches.

    job.sh python tests/quality.py <speech.wav> <refs.json> <results.jsonl>

refs.json: [{"text", "start", "seconds"}] pieces of speech.wav. Prints figures only."""
import json
import os
import re
import sys
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from worker.engine import SAMPLE_RATE, Clip, Engine  # noqa: E402


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def errors(ref: list[str], got: list[str]) -> int:
    row = list(range(len(got) + 1))
    for i, r in enumerate(ref, 1):
        last, row[0] = row[0], i
        for j, g in enumerate(got, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (r != g))
    return row[-1]


def main() -> None:
    speech_path, refs_path, results = sys.argv[1:4]
    with wave.open(speech_path) as file:
        speech = np.frombuffer(file.readframes(file.getnframes()), "<i2").astype(np.float32) / 32768
    refs = [r for r in json.load(open(refs_path)) if r["seconds"] < 34]
    clips = [speech[int(r["start"] * SAMPLE_RATE):int((r["start"] + r["seconds"]) * SAMPLE_RATE)] for r in refs]
    engine = Engine(os.environ["WHISPER_WEIGHTS"])
    engine.warm_up()
    base = None
    for batch, language in ((1, "it"), (8, "it"), (16, "it"), (8, None)):
        started, texts = time.monotonic(), []
        for i in range(0, len(clips), batch):
            texts += [r.text for r in engine.transcribe([Clip(c, language) for c in clips[i:i + batch]])]
        elapsed = time.monotonic() - started
        base = base or texts
        total = sum(len(words(r["text"])) for r in refs)
        row = {"kind": "quality", "job": os.environ.get("SLURM_JOB_ID"), "node": os.uname().nodename,
               "batch": batch, "language": language, "clips": len(clips), "seconds": round(elapsed, 1),
               "wer": round(sum(errors(words(r["text"]), words(t)) for r, t in zip(refs, texts)) / total, 4),
               "clips_with_other_words_than_batch_1": sum(words(a) != words(b) for a, b in zip(base, texts))}
        with open(results, "a") as out:
            out.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()

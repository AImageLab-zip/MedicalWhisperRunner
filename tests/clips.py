"""Text of a set of clips, one at a time with the model loaded.

    job.sh python tests/clips.py <clips.npz> <manifest.jsonl> <language, or "own"> <results.jsonl>

clips.npz: one int16 array at 16 kHz for each id. "own": "en" for the clips whose `lang` is "en", "it" otherwise."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from worker.engine import Clip, Engine  # noqa: E402

clips, manifest, language, results = np.load(sys.argv[1]), *sys.argv[2:5]
engine = Engine(os.environ["WHISPER_WEIGHTS"])
engine.warm_up()
with open(results, "w") as out:
    for line in open(manifest):
        entry = json.loads(line)
        chosen = language if language != "own" else "en" if entry["lang"] == "en" else "it"
        samples = clips[entry["id"]].astype(np.float32) / 32768
        started = time.monotonic()
        text = engine.transcribe([Clip(samples, chosen)])[0].text
        out.write(json.dumps({"id": entry["id"], "text": text, "secs": round(time.monotonic() - started, 3)},
                             ensure_ascii=False) + "\n")
        out.flush()
print("done", results, torch.cuda.get_device_name(0), flush=True)

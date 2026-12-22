"""Cohere Transcribe 2 (CohereLabs, Apache-2.0) through its implementation in Transformers:
batches of short clips in, text and word times out. Nothing here logs or stores audio or text."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
from transformers.utils import logging

logging.disable_progress_bar()

REPO = "CohereLabs/cohere-transcribe-2.0"
REVISION = "e7a14c47621a0b2f905fe22e42f601ac0e218201"
FILES = (
    "config.json", "generation_config.json", "processor_config.json", "tokenizer.json",
    "tokenizer_config.json", "chat_template.jinja", "alignment_tokenizer/tokenizer.json",
    "alignment_tokenizer/tokenizer_config.json", "model.safetensors",
)
SAMPLE_RATE = 16_000
MAX_CLIP_SECONDS = 35.0
"""The model splits longer audio by itself, which would hide work from the gateway's batching."""


@dataclass
class Clip:
    samples: np.ndarray
    """Mono floats at 16 kHz, at most MAX_CLIP_SECONDS."""
    language: str | None = None
    words: bool = False


@dataclass
class Result:
    text: str
    words: list[tuple[str, float, float]] = field(default_factory=list)


def all_words(times: dict) -> list[tuple[str, float, float]]:
    """The timed words, and in their places those the aligner could not time, at the end of the one before:
    subtitles made of these words must not lose any."""
    timed = iter([(w["text"], *map(float, w["timestamp"])) for w in times["chunks"]])
    untimed = {w["index"]: w["text"] for w in times["unaligned_words"]}
    words, end = [], 0.0
    for index in range(len(times["chunks"]) + len(untimed)):
        word = (untimed[index], end, end) if index in untimed else next(timed)
        end = word[2]
        words.append(word)
    return words


class Engine:
    def __init__(self, weights: str | Path) -> None:
        weights = Path(weights)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(weights, local_files_only=True)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(weights, dtype=dtype, local_files_only=True)
        self.model.to(self.device).eval()
        self.cudnn = False      # see transcribe()

    def transcribe(self, clips: list[Clip]) -> list[Result]:
        languages = [clip.language for clip in clips]
        inputs = self.processor.apply_transcription_request(
            [clip.samples for clip in clips], language=languages, transcript_mode="clean")
        inputs = inputs.to(self.device, dtype=self.model.dtype)
        index = inputs.pop("audio_chunk_index", None)
        if index is not None and len(index) != len(clips):
            raise ValueError("a clip is longer than the model takes in one piece")
        words = any(clip.words for clip in clips)
        # cuDNN prepares every convolution again for each new shape of batch (about a second), and
        # here nearly every batch has a new one. The text is the same without it.
        with torch.inference_mode(), torch.backends.cudnn.flags(enabled=self.cudnn):
            output = self.model.generate(**inputs, return_alignment_logits=words)
        sequences = output.sequences if words else output
        texts = [t.strip() for t in self.processor.decode(sequences, skip_special_tokens=True)]
        results = [Result(text) for text in texts]
        if words:
            timed = self.processor.align_word_timestamps(
                texts, output.alignment_logits, inputs["attention_mask"], language=languages)
            for clip, result, times in zip(clips, results, timed):
                if clip.words:
                    result.words = all_words(times)
        del inputs, output, sequences
        # Every shape leaves its own blocks in PyTorch's cache, which would grow over the shards booked.
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return results

    def warm_up(self) -> float:
        """Seconds of a first call, which also loads CUDA's kernels."""
        started = time.monotonic()
        self.transcribe([Clip(np.zeros(SAMPLE_RATE * 2, np.float32), "en", True)])
        return time.monotonic() - started

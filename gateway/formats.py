"""The pieces of one recording put together: text, segments, subtitles, verbose JSON."""
import re

from .audio import RATE

SENTENCE_END = re.compile(r"[.?!…。？！][\"'»”)]*$")
MAX_SEGMENT_SECONDS, MAX_SEGMENT_CHARS, PAUSE = 7.0, 84, 0.8
"""Two lines of a subtitle, at a readable pace."""


def is_cjk(text: str) -> bool:
    """Mostly Chinese or Japanese, written without spaces."""
    letters = [c for c in text if c.isalnum()]
    return bool(letters) and sum("\u3040" <= c <= "\u30ff" or "\u3400" <= c <= "\u9fff" for c in letters) * 2 > len(letters)


def space(before: str, after: str) -> str:
    """What goes between two pieces of text."""
    return "" if not before or not after or (is_cjk(before) and is_cjk(after)) else " "


def join(texts: list[str]) -> str:
    whole = ""
    for text in texts:
        whole += space(whole[-40:], text) + text
    return whole


def segments(words: list[tuple[str, float, float]]) -> list[tuple[float, float, str]]:
    out, current = [], []

    def flush() -> None:
        if current:
            text = join_words([w[0] for w in current])
            out.append((current[0][1], max(w[2] for w in current), text))
            current.clear()

    for word in words:
        if current and (word[1] - current[-1][2] > PAUSE or word[2] - current[0][1] > MAX_SEGMENT_SECONDS
                        or sum(len(w[0]) + 1 for w in current) + len(word[0]) > MAX_SEGMENT_CHARS):
            flush()
        current.append(word)
        if SENTENCE_END.search(word[0]):
            flush()
    flush()
    return out


def join_words(words: list[str]) -> str:
    return ("" if is_cjk("".join(words)) else " ").join(words)


def clock(seconds: float, mark: str) -> str:
    ms = round(seconds * 1000)
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02}{mark}{ms % 1000:03}"


def srt(parts: list[tuple[float, float, str]]) -> str:
    return "".join(f"{i}\n{clock(a, ',')} --> {clock(b, ',')}\n{text}\n\n" for i, (a, b, text) in enumerate(parts, 1))


def vtt(parts: list[tuple[float, float, str]]) -> str:
    return "WEBVTT\n\n" + "".join(f"{clock(a, '.')} --> {clock(b, '.')}\n{text}\n\n" for a, b, text in parts)


def verbose(text: str, words: list, samples: int, language: str | None, granularities: set[str]) -> dict:
    duration = round(samples / RATE, 2)
    body = {"task": "transcribe", "language": language or "unknown", "duration": duration, "text": text,
            "usage": {"type": "duration", "seconds": duration}}
    if "segment" in granularities:
        # the fields the type requires and this model has no figures for are neutral
        body["segments"] = [
            {"id": i, "seek": 0, "start": a, "end": b, "text": t, "tokens": [], "temperature": 0.0,
             "avg_logprob": 0.0, "compression_ratio": 1.0, "no_speech_prob": 0.0}
            for i, (a, b, t) in enumerate(segments(words))]
    if "word" in granularities:
        # as OpenAI's, without the punctuation around them
        body["words"] = [{"word": re.sub(r"^\W+|\W+$", "", w) or w, "start": a, "end": b} for w, a, b in words]
    return body

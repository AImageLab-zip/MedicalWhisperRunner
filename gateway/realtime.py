"""A live transcription session: OpenAI's Realtime events, `intent=transcription`.

The model does not stream, so the audio of an utterance is transcribed again and again while it grows.
A delta can only add text: a word goes out once two passes in a row agree on it, and the `completed`
event carries the final, corrected text. A long utterance is cut at pauses: the text before the cut is
settled and only the rest is transcribed again."""
import asyncio
import base64
import binascii
import copy
import difflib
import json
import re
import secrets
import time

import numpy as np
import soxr
from fastapi import WebSocket, WebSocketDisconnect

from . import config
from .audio import RATE, quietest
from .dispatch import Dispatcher
from .errors import APIError
from .formats import is_cjk, join, space
from .vad import FRAME, Voice

CLIENT_RATE = 24_000
FIRST_PARTIAL, PARTIAL_EVERY = 0.8, 1.0
"""Seconds of new audio before the first and the next partial passes. Under load they come less often:
a session never has more than one waiting."""
SETTLE_AFTER, SETTLE_FROM = 20.0, 10.0
"""An utterance longer than the first is cut, at its quietest point after the second."""
VAD_DEFAULTS = {"type": "server_vad", "threshold": 0.5, "prefix_padding_ms": 300, "silence_duration_ms": 500}
MAX_EVENT_BYTES = 15 * 2**20


def bad(message: str, param: str | None = None, code: str | None = "invalid_value") -> APIError:
    return APIError(400, message, param=param, code=code)


def session_settings(change: dict, current: dict | None = None) -> dict:
    """The settings `current` with a client's `session` object applied, checked."""
    if not isinstance(change, dict) or change.get("type", "transcription") != "transcription":
        raise bad("Only sessions of type 'transcription' are served.", "session.type")
    new = copy.deepcopy(current) if current else {"type": "transcription", "audio": {"input": {
        "format": {"type": "audio/pcm", "rate": CLIENT_RATE}, "noise_reduction": None,
        "transcription": {"model": config.MODEL_ID, "language": None}, "turn_detection": dict(VAD_DEFAULTS)}}}
    if change.get("include"):
        raise bad("This model gives no log probabilities.", "session.include", "unsupported_parameter")
    audio = change.get("audio") or {}
    given = audio.get("input") if isinstance(audio, dict) else None
    if given is None:
        return new
    if not isinstance(given, dict):
        raise bad("Expected an object.", "session.audio.input")
    settings = new["audio"]["input"]
    if (form := given.get("format")) is not None:
        if not isinstance(form, dict) or form.get("type") != "audio/pcm" or form.get("rate", CLIENT_RATE) != CLIENT_RATE:
            raise bad("The only audio format is 'audio/pcm' at 24000 Hz.", "session.audio.input.format")
    if (asked := given.get("transcription")) is not None:
        where = "session.audio.input.transcription"
        if not isinstance(asked, dict):
            raise bad("Expected an object.", where)
        if asked.get("model") is not None and asked["model"] not in config.MODEL_ALIASES:
            raise bad(f"The model '{asked['model']}' does not exist.", where + ".model", "model_not_found")
        if asked.get("keywords"):
            raise bad("This model takes no keywords.", where + ".keywords", "unsupported_parameter")
        from .app import check_language
        language = check_language(asked.get("language"), asked.get("languages") or [], where + ".language")
        settings["transcription"] = {"model": asked.get("model") or settings["transcription"]["model"],
                                     "language": language}
    if "turn_detection" in given:
        turns = given["turn_detection"]
        where = "session.audio.input.turn_detection"
        if turns is None:
            settings["turn_detection"] = None
        elif not isinstance(turns, dict) or turns.get("type") != "server_vad":
            raise bad("turn_detection is 'server_vad' or null.", where)
        else:
            merged = VAD_DEFAULTS | (settings["turn_detection"] or {}) | {
                k: v for k, v in turns.items() if k in VAD_DEFAULTS and v is not None}
            limits = {"threshold": (0, 1), "prefix_padding_ms": (0, 5000), "silence_duration_ms": (100, 10000)}
            for name, (low, high) in limits.items():
                if isinstance(merged[name], bool) or not isinstance(merged[name], (int, float)) \
                        or not low <= merged[name] <= high:
                    raise bad(f"{name} goes from {low} to {high}.", f"{where}.{name}")
            settings["turn_detection"] = merged
    return new


def plain(word: str) -> str:
    return re.sub(r"\W+", "", word).lower() or word


def units(text: str) -> list[str]:
    """What a delta is made of: words, or characters where they are not separated."""
    return [c for c in text if not c.isspace()] if is_cjk(text) else text.split()


def compare(said: list[str], text: str) -> tuple[list[str], list[str]]:
    """The words of `text` that come after those already `said`, and those `said` that go beyond it: one of
    the two is empty. The words in common may differ a little."""
    words = units(text)
    a, b = [plain(w) for w in said], [plain(w) for w in words]
    at_a = at_b = 0
    for match in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
        if match.size:
            at_a, at_b = match.a + match.size, match.b + match.size
    # beyond the last word in common, word for word
    pairs = min(len(a) - at_a, len(b) - at_b)
    return words[at_b + pairs:], said[at_a + pairs:]


class Item:
    """One utterance."""

    def __init__(self, before: str | None) -> None:
        self.id = "item_" + secrets.token_hex(10)
        self.before = before
        self.audio = np.empty(0, np.int16)      # what is not settled yet
        self.seconds = 0.0                      # of the whole utterance
        self.voiced = 0                         # where voice was last heard in the unsettled audio
        self.settled: list[asyncio.Task] = []   # one for each piece cut off, in order
        self.said: list[str] = []               # words of the unsettled audio already sent
        self.sent = ""                          # everything sent
        self.last: list[str] = []               # the last pass over the unsettled audio
        self.passed = 0.0                       # seconds of it that pass had
        self.partial: asyncio.Task | None = None
        self.epoch = 0                          # a cut makes the pass under way worthless
        self.cutting = False                    # until it is known which words sent are beyond the cut


class Session:
    def __init__(self, ws: WebSocket, dispatcher: Dispatcher, settings: dict | None) -> None:
        self.ws, self.dispatcher = ws, dispatcher
        self.id = "sess_" + secrets.token_hex(12)
        self.settings = session_settings({}, settings)
        self.resampler = soxr.ResampleStream(CLIENT_RATE, RATE, 1, dtype="int16", quality="HQ")
        self.voice = Voice()
        self.waiting = np.empty(0, np.int16)    # less than one VAD frame
        self.padding = np.empty(0, np.int16)    # the last audio before speech
        self.heard = 0                          # samples at 16 kHz since the session began
        self.item: Item | None = None
        self.speaking = False
        self.silence = 0.0
        self.last_item: str | None = None
        self.tasks: set[asyncio.Task] = set()
        self.lock = asyncio.Lock()              # events of an utterance leave in order

    @property
    def input(self) -> dict:
        return self.settings["audio"]["input"]

    def spawn(self, coroutine) -> asyncio.Task:
        task = asyncio.create_task(coroutine)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    async def send(self, kind: str, **fields) -> None:
        try:
            await self.ws.send_text(json.dumps(
                {"type": kind, "event_id": "event_" + secrets.token_hex(10), **fields}, ensure_ascii=False))
        except (RuntimeError, WebSocketDisconnect):     # the client left: run() sees it too
            pass

    def describe(self) -> dict:
        return {"id": self.id, "object": "realtime.transcription_session", "expires_at": self.expires,
                "include": None, **self.settings}

    # --- what the client sends -----------------------------------------------------

    async def run(self) -> None:
        self.expires = int(time.time() + config.MAX_SESSION_SECONDS)
        await self.send("session.created", session=self.describe())
        try:
            async with asyncio.timeout(config.MAX_SESSION_SECONDS):
                while True:
                    await self.handle(await self.ws.receive_text())
        except TimeoutError:
            await self.send("error", error={"type": "invalid_request_error", "code": "session_expired",
                                            "message": "The session reached its maximum duration.",
                                            "param": None, "event_id": None})
            await self.ws.close(1000)
        except (WebSocketDisconnect, RuntimeError, KeyError):
            pass
        finally:
            for task in list(self.tasks):
                task.cancel()

    async def handle(self, text: str) -> None:
        event = {}
        try:
            try:
                event = json.loads(text) if len(text) <= MAX_EVENT_BYTES else None
            except ValueError:
                event = None
            if not isinstance(event, dict):
                event = {}
                raise bad("Expected a JSON object of at most 15 MB.", code="invalid_event")
            match event.get("type"):
                case "input_audio_buffer.append":
                    await self.append(event.get("audio"))
                case "input_audio_buffer.commit":
                    await self.commit()
                case "input_audio_buffer.clear":
                    self.clear()
                    await self.send("input_audio_buffer.cleared")
                case "session.update":
                    if not isinstance(event.get("session"), dict):
                        raise bad("The session object is missing.", "session")
                    before = self.input["turn_detection"]
                    self.settings = session_settings(event["session"], self.settings)
                    if (before is None) != (self.input["turn_detection"] is None):
                        self.clear()
                    await self.send("session.updated", session=self.describe())
                case kind:
                    raise bad(f"Event '{kind}' is not supported in a transcription session.", "type")
        except APIError as error:
            await self.send("error", error=error.body() | {"event_id": event.get("event_id")})

    def clear(self) -> None:
        if self.item is not None:
            self.item.epoch += 1
            for task in [self.item.partial, *self.item.settled]:
                if task is not None:
                    task.cancel()
        self.item, self.speaking, self.silence = None, False, 0.0
        self.waiting = self.padding = np.empty(0, np.int16)

    async def append(self, audio) -> None:
        try:
            pcm = base64.b64decode(audio, validate=True)
            samples = np.frombuffer(pcm, "<i2")
        except (TypeError, ValueError, binascii.Error):
            raise bad("'audio' is base64 of 16-bit mono PCM at 24 kHz.", "audio") from None
        self.waiting = np.concatenate([self.waiting, self.resampler.resample_chunk(samples)])
        frames = len(self.waiting) // FRAME
        turns = self.input["turn_detection"]
        for i in range(frames):
            await self.frame(self.waiting[i * FRAME:(i + 1) * FRAME], turns)
            if i % 50 == 49:
                await asyncio.sleep(0)      # a big append does not hold up the other sessions
        self.waiting = self.waiting[frames * FRAME:]

    async def frame(self, samples: np.ndarray, turns: dict | None) -> None:
        voice = self.voice(samples)
        self.heard += FRAME
        if turns is None:
            if self.item is None:
                self.item = Item(self.last_item)
            self.add(samples, voice >= 0.4)
            return
        if not self.speaking:
            keep = int(turns["prefix_padding_ms"] / 1000 * RATE)
            self.padding = np.concatenate([self.padding, samples])[-(keep + FRAME):]
            if voice >= turns["threshold"]:
                self.speaking, self.silence = True, 0.0
                self.item = Item(self.last_item)
                await self.send("input_audio_buffer.speech_started", item_id=self.item.id,
                                audio_start_ms=max(0, (self.heard - len(self.padding)) * 1000 // RATE))
                self.add(self.padding, True)
                self.padding = self.padding[:0]
            return
        self.add(samples, voice >= turns["threshold"])
        self.silence = self.silence + FRAME / RATE if voice < turns["threshold"] - 0.15 else 0.0
        if self.silence * 1000 >= turns["silence_duration_ms"]:
            await self.send("input_audio_buffer.speech_stopped", item_id=self.item.id,
                            audio_end_ms=self.heard * 1000 // RATE)
            await self.finish()

    async def commit(self) -> None:
        if self.input["turn_detection"] is None and len(self.waiting):
            await self.frame(np.pad(self.waiting, (0, FRAME - len(self.waiting))), None)
            self.waiting = self.waiting[:0]
        if self.item is None or self.item.seconds < 0.1:
            raise bad("The input audio buffer is empty, or has less than 100 ms of audio.",
                      code="input_audio_buffer_commit_empty")
        await self.finish()

    # --- utterances -------------------------------------------------------------------

    def add(self, samples: np.ndarray, voice: bool) -> None:
        item = self.item
        item.audio = np.concatenate([item.audio, samples])
        item.seconds += len(samples) / RATE
        if voice:
            item.voiced = len(item.audio)
        length = len(item.audio) / RATE
        if length > SETTLE_AFTER:
            self.settle(item, quietest(item.audio, int(SETTLE_FROM * RATE), len(item.audio)))
        elif item.partial is None and item.voiced and \
                length - item.passed >= (PARTIAL_EVERY if item.passed else FIRST_PARTIAL):
            item.partial = self.spawn(self.pass_over(item))

    async def ask(self, samples: np.ndarray) -> str:
        return (await self.dispatcher.transcribe(samples, self.input["transcription"]["language"], live=True))["text"]

    async def pass_over(self, item: Item) -> None:
        """A partial pass: sends the words it and the pass before agree on."""
        epoch = item.epoch
        try:
            item.passed = len(item.audio) / RATE
            words = units(await self.ask(item.audio))
            if epoch != item.epoch:
                return
            agreed = 0
            for a, b in zip(words, item.last):
                if plain(a) != plain(b):
                    break
                agreed += 1
            item.last = words
            if agreed > len(item.said) and not item.cutting:
                await self.delta(item, words[len(item.said):agreed], epoch)
        except APIError:
            pass        # the final pass will tell
        finally:
            if epoch == item.epoch:
                item.partial = None

    async def delta(self, item: Item, words: list[str], epoch: int) -> None:
        async with self.lock:
            if epoch != item.epoch:
                return
            text = join(words)
            text = space(item.sent[-40:], text) + text
            item.sent += text
            item.said += words
            await self.send("conversation.item.input_audio_transcription.delta", item_id=item.id,
                            content_index=0, delta=text)

    def settle(self, item: Item, cut: int) -> None:
        """Cuts off the audio before `cut` and transcribes it for good."""
        samples, item.audio = item.audio[:cut], item.audio[cut:]
        spoken, before = item.voiced > 0, item.settled[-1] if item.settled else None
        if item.partial is not None:
            item.partial.cancel()
        item.epoch += 1
        item.partial, item.last, item.passed, item.cutting = None, [], 0.0, True
        item.voiced = max(0, item.voiced - cut)
        item.settled.append(self.spawn(self.last_pass(item, samples, spoken, before)))

    async def last_pass(self, item: Item, samples: np.ndarray, spoken: bool, before: asyncio.Task | None) -> str:
        text = await self.ask(samples) if spoken else ""     # on silence the model may make words up
        if before is not None:
            await asyncio.wait({before})        # deltas in the order of the audio
        async with self.lock:
            rest, item.said = compare(item.said, text)
            if rest:
                delta = join(rest)
                delta = space(item.sent[-40:], delta) + delta
                item.sent += delta
                await self.send("conversation.item.input_audio_transcription.delta", item_id=item.id,
                                content_index=0, delta=delta)
            item.cutting = item.settled[-1] is not asyncio.current_task()
        return text

    async def finish(self) -> None:
        """The utterance is over."""
        item, self.item = self.item, None
        self.speaking, self.silence, self.last_item = False, 0.0, item.id
        self.settle(item, len(item.audio))
        body = {"id": item.id, "object": "realtime.item", "type": "message", "role": "user", "status": "completed",
                "content": [{"type": "input_audio", "transcript": None}]}
        await self.send("input_audio_buffer.committed", item_id=item.id, previous_item_id=item.before)
        await self.send("conversation.item.added", item=body, previous_item_id=item.before)
        await self.send("conversation.item.done", item=body, previous_item_id=item.before)
        self.spawn(self.complete(item))

    async def complete(self, item: Item) -> None:
        kind = "conversation.item.input_audio_transcription."
        try:
            text = join([t for t in await asyncio.gather(*item.settled) if t])
        except APIError as error:
            await self.send(kind + "failed", item_id=item.id, content_index=0, error=error.body())
            return
        await self.send(kind + "completed", item_id=item.id, content_index=0, transcript=text,
                        usage={"type": "duration", "seconds": round(item.seconds, 2)})

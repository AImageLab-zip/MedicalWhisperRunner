"""The gateway through the official OpenAI client, with workers that have no model (fake_worker.py)
and a voice detector that only looks at loudness.   uv run --group gateway --group dev pytest"""
import asyncio
import base64
import io
import json
import os
import re
import socket
import tempfile
import threading
import time
import wave

import numpy as np
import pytest

os.environ["KEYS_FILE"] = tempfile.mkdtemp() + "/keys.json"
os.environ["WORKER_TOKEN"] = "worker-secret"
os.environ["NO_WORKER_TIMEOUT"] = "3"

import openai  # noqa: E402
import uvicorn  # noqa: E402

from gateway import app as service  # noqa: E402
from gateway import config, realtime  # noqa: E402
from gateway.keys import Keys, digest  # noqa: E402

from fake_worker import FakeWorker  # noqa: E402


class Loudness:
    def __call__(self, frame):
        return float(np.abs(frame).max() > 1000)


realtime.Voice = Loudness
POOL = service.pools["cohere-transcribe-2.0"]
KEY = "sk-test"


@pytest.fixture(scope="session")
def url():
    keys = Keys()
    keys.clients = {"tester": {"sha256": digest(KEY), "created": 0}}
    keys.save()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(service.app, "127.0.0.1", port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.02)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True


@pytest.fixture
def workers(url):
    """start(...) connects a fake worker; all leave at the end of the test."""
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    running = []

    def start(**options) -> FakeWorker:
        before = len(POOL.workers)
        worker = FakeWorker(url.replace("http", "ws") + "/internal/worker", "worker-secret", **options)
        running.append(asyncio.run_coroutine_threadsafe(worker.run(), loop))
        until(lambda: len(POOL.workers) > before)
        return worker

    yield start
    for future in running:
        future.cancel()
    until(lambda: not POOL.workers)
    loop.call_soon_threadsafe(loop.stop)


def until(condition, seconds=5):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "waited too long"
        time.sleep(0.01)


@pytest.fixture
def client(url):
    return openai.OpenAI(api_key=KEY, base_url=url + "/v1", max_retries=0)


def tone(seconds: float, rate: int = 16000) -> np.ndarray:
    return (np.sin(np.arange(int(seconds * rate)) * 440 * 2 * np.pi / rate) * 8000).astype(np.int16)


def wav(samples: np.ndarray, rate: int = 16000) -> tuple[str, bytes]:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as file:
        file.setparams((1, 2, rate, 0, "NONE", ""))
        file.writeframes(samples.tobytes())
    return "speech.wav", buffer.getvalue()


# --- files --------------------------------------------------------------------------


def test_json_and_text(client, workers):
    workers()
    answer = client.audio.transcriptions.create(model="whisper-1", file=wav(tone(2)), language="it", prompt="ignored")
    assert answer.text == "pezzo di 2.0 secondi." and answer.usage.seconds == 2.0
    assert client.audio.transcriptions.create(
        model="cohere-transcribe-2.0", file=wav(tone(2)), response_format="text").strip() == "pezzo di 2.0 secondi."


def test_other_rates_are_resampled(client, workers):
    workers()
    assert "3.0" in client.audio.transcriptions.create(model="whisper-1", file=wav(tone(3, 44100), 44100)).text


def test_long_audio_is_cut_at_the_pause_and_batched(client, workers):
    worker = workers()
    speech = np.concatenate([tone(25), np.zeros(8000, np.int16), tone(27), np.zeros(8000, np.int16), tone(5)])
    answer = client.audio.transcriptions.create(
        model="whisper-1", file=wav(speech), response_format="verbose_json",
        timestamp_granularities=["word", "segment"], language="it")
    sizes = [c["samples"] / 16000 for batch in worker.batches for c in batch]
    assert len(sizes) == 3 and abs(sizes[0] - 25.25) < 0.3 and abs(sizes[1] - 27.5) < 0.3
    assert abs(answer.duration - 58) < 0.01 and answer.language == "it"
    assert answer.words[0].start == 0 and answer.words[-1].end == pytest.approx(58, abs=0.1)
    assert [w.word for w in answer.words[:2]] == ["pezzo", "di"] and answer.words[3].word == "secondi"
    starts = [s.start for s in answer.segments]
    assert starts == sorted(starts) and " ".join(s.text for s in answer.segments) == answer.text


def test_subtitles(client, workers):
    workers()
    srt = client.audio.transcriptions.create(model="whisper-1", file=wav(tone(4)), response_format="srt")
    assert srt == "1\n00:00:00,000 --> 00:00:04,000\npezzo di 4.0 secondi.\n\n"
    vtt = client.audio.transcriptions.create(model="whisper-1", file=wav(tone(4)), response_format="vtt")
    assert vtt.startswith("WEBVTT\n\n00:00:00.000 --> 00:00:04.000\npezzo")


def test_stream(client, workers):
    workers()
    events = list(client.audio.transcriptions.create(model="whisper-1", file=wav(tone(70)), stream=True))
    assert [e.type for e in events] == ["transcript.text.delta"] * (len(events) - 1) + ["transcript.text.done"]
    assert len(events) >= 4 and "".join(e.delta for e in events[:-1]) == events[-1].text


@pytest.mark.parametrize("options, error, param", [
    ({"model": "gpt-9"}, openai.NotFoundError, "model"),
    ({"language": "xx"}, openai.BadRequestError, "language"),
    ({"extra_body": {"keywords": ["aorta"]}}, openai.BadRequestError, "keywords"),
    ({"response_format": "diarized_json"}, openai.BadRequestError, "response_format"),
    ({"extra_body": {"known_speaker_names": ["a"]}}, openai.BadRequestError, "response_format"),
    ({"include": ["logprobs"]}, openai.BadRequestError, "include"),
    ({"timestamp_granularities": ["word"]}, openai.BadRequestError, "timestamp_granularities"),
    ({"response_format": "srt", "stream": True}, openai.BadRequestError, "stream"),
    ({"file": ("x.wav", b"not audio")}, openai.BadRequestError, "file"),
    ({"file": ("x.wav", b"")}, openai.BadRequestError, "file"),
])
def test_errors(client, workers, options, error, param):
    with pytest.raises(error) as caught:
        client.audio.transcriptions.create(**{"model": "whisper-1", "file": wav(tone(1))} | options)
    assert caught.value.param == param and caught.value.type == "invalid_request_error"


def test_too_large(client, monkeypatch):
    monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", 10_000)
    with pytest.raises(openai.APIStatusError) as caught:
        client.audio.transcriptions.create(model="whisper-1", file=wav(tone(9)))
    assert caught.value.status_code == 413


def test_keys_and_models(url, client):
    assert {m.id for m in client.models.list()} == {"whisper-1", "cohere-transcribe-2.0"}
    assert client.models.retrieve("whisper-1").object == "model"
    with pytest.raises(openai.AuthenticationError) as caught:
        openai.OpenAI(api_key="wrong", base_url=url + "/v1").models.list()
    assert caught.value.code == "invalid_api_key"
    keys = Keys()
    keys.load()
    keys.clients["guest"] = {"sha256": digest("sk-guest"), "created": 0}
    keys.save()
    guest = openai.OpenAI(api_key="sk-guest", base_url=url + "/v1", max_retries=0)
    guest.models.list()
    keys.clients.pop("guest")
    keys.save()
    with pytest.raises(openai.AuthenticationError):
        guest.models.list()


def test_no_worker(client):
    with pytest.raises(openai.InternalServerError) as caught:
        client.audio.transcriptions.create(model="whisper-1", file=wav(tone(1)))
    assert caught.value.status_code == 503


def test_worker_lost_with_a_batch(client, workers):
    lost = workers(die_on=1)
    threading.Timer(0.3, workers).start()
    answer = client.audio.transcriptions.create(model="whisper-1", file=wav(tone(2)))
    assert answer.text == "pezzo di 2.0 secondi." and len(lost.batches) == 1


def test_clients_together_share_batches(url, workers):
    worker = workers(delay=0.3)

    async def many():
        async with openai.AsyncOpenAI(api_key=KEY, base_url=url + "/v1", max_retries=0) as client:
            return await asyncio.gather(*[
                client.audio.transcriptions.create(model="whisper-1", file=wav(tone(1 + i / 10))) for i in range(17)])
    answers = asyncio.run(many())
    assert [a.text for a in answers] == [f"pezzo di {1 + i / 10:.1f} secondi." for i in range(17)]
    assert len(worker.batches) <= 6 and max(map(len, worker.batches)) <= config.MAX_BATCH_CLIPS


# --- live ------------------------------------------------------------------------------

WORDS = "uno due tre quattro cinque sei sette otto nove dieci undici dodici".split()


def counted(_samples: bytes, n: int) -> str:
    """One word a second; the last one is still wrong while the audio grows."""
    whole = int(n / 16000)
    return " ".join([WORDS[i % 12] for i in range(whole)] + (["ehm"] if n % 16000 > 8000 else []))


async def speak(connection, seconds, silent=False, step=0.1):
    pcm = tone(seconds, 24000) if isinstance(seconds, (int, float)) else seconds
    if silent:
        pcm = pcm * 0
    size = int(24000 * step)
    for i in range(0, len(pcm), size):
        await connection.input_audio_buffer.append(audio=base64.b64encode(pcm[i:i + size].tobytes()).decode())
        await asyncio.sleep(step / 10)      # ten times faster than speech


async def collect(connection, until_type: str, count: int = 1) -> list:
    events = []
    async with asyncio.timeout(15):
        while sum(e.type == until_type for e in events) < count:
            events.append(await connection.recv())
    return events


COMPLETED = "conversation.item.input_audio_transcription.completed"
DELTA = "conversation.item.input_audio_transcription.delta"


def live(url, body, key=KEY, **query):
    async def main():
        async with openai.AsyncOpenAI(api_key=key, base_url=url + "/v1", max_retries=0) as client:
            async with client.realtime.connect(
                    model="whisper-1", extra_query={"intent": "transcription"} | query) as connection:
                return await body(connection)
    return asyncio.run(main())


def test_live_manual(url, workers):
    workers(text=counted)

    async def body(connection):
        await connection.session.update(session={"type": "transcription", "audio": {"input": {
            "transcription": {"model": "whisper-1", "language": "it"}, "turn_detection": None}}})
        await speak(connection, 8.2)
        await connection.input_audio_buffer.commit()
        return await collect(connection, COMPLETED)
    events = live(url, body)
    assert [e.type for e in events[:2]] == ["session.created", "session.updated"]
    assert events[1].session.audio.input.turn_detection is None
    deltas = [e.delta for e in events if e.type == DELTA]
    assert len(deltas) >= 3 and "ehm" not in "".join(deltas)
    assert "".join(deltas) == events[-1].transcript == "uno due tre quattro cinque sei sette otto"
    assert "input_audio_buffer.committed" in [e.type for e in events]


def test_live_turns(url, workers):
    workers(text=counted)

    async def body(connection):
        for seconds in (3.1, 2.1):
            await speak(connection, 0.6, silent=True)
            await speak(connection, seconds)
        await speak(connection, 0.8, silent=True)
        return await collect(connection, COMPLETED, 2)
    events = live(url, body)
    kinds = [e.type for e in events]
    assert kinds.count("input_audio_buffer.speech_started") == kinds.count("input_audio_buffer.speech_stopped") == 2
    started = [e for e in events if e.type == "input_audio_buffer.speech_started"]
    assert abs(started[0].audio_start_ms - 300) < 80
    committed = [e for e in events if e.type == "input_audio_buffer.committed"]
    assert committed[1].previous_item_id == committed[0].item_id
    assert [e.transcript for e in events if e.type == COMPLETED] == ["uno due tre ehm", "uno due ehm"]


def numbered(seconds: int) -> np.ndarray:
    """Audio whose level tells its second."""
    return np.repeat(np.arange(seconds) * 100 + 2000, 24000).astype(np.int16)


def by_level(samples: bytes, _n: int) -> str:
    levels, counts = np.unique(np.round((np.frombuffer(samples, "<i2") - 2000) / 100).astype(int), return_counts=True)
    return " ".join(f"s{level}" for level, count in zip(levels, counts) if count > 8000)


def test_live_long_utterance(url, workers):
    """Cut while it grows: every word once, in order, in the deltas as in the final text."""
    worker = workers(text=by_level)

    async def body(connection):
        await connection.session.update(session={"type": "transcription", "audio": {"input": {"turn_detection": None}}})
        await speak(connection, numbered(50))
        await connection.input_audio_buffer.commit()
        return await collect(connection, COMPLETED)
    events = live(url, body)
    deltas = "".join(e.delta for e in events if e.type == DELTA)
    assert deltas.split() == [f"s{i}" for i in range(50)]
    assert events[-1].transcript == deltas
    assert max(c["samples"] for b in worker.batches for c in b) <= 21 * 16000


def test_live_errors(url, client, workers):
    async def body(connection):
        await connection.send({"type": "response.create", "event_id": "mine"})
        await connection.input_audio_buffer.commit()
        await connection.send({"type": "input_audio_buffer.append", "audio": "%%"})
        await connection.session.update(session={"type": "transcription", "audio": {"input": {
            "transcription": {"model": "whisper-1", "keywords": ["aorta"]}}}})
        await connection.session.update(session={"type": "realtime"})
        return await collect(connection, "error", 5)
    errors = [e.error for e in live(url, body) if e.type == "error"]
    assert errors[0].event_id == "mine" and errors[1].code == "input_audio_buffer_commit_empty"
    assert errors[2].param == "audio" and errors[3].param.endswith("keywords") and errors[4].param == "session.type"
    for key, query, status in (("wrong", {}, 401), (KEY, {"intent": "conversation"}, 400)):
        with pytest.raises(Exception) as caught:
            live(url, body, key, **query)
        assert str(status) in str(caught.value)


def test_client_secret(url, client, workers, monkeypatch):
    workers(text=counted)
    secret = client.realtime.client_secrets.create(
        expires_after={"anchor": "created_at", "seconds": 60},
        session={"type": "transcription", "audio": {"input": {
            "transcription": {"model": "whisper-1", "language": "it"}, "turn_detection": None}}})
    assert secret.value.startswith("ek_") and secret.session.audio.input.transcription.language == "it"
    with pytest.raises(openai.AuthenticationError):     # good for live sessions only
        openai.OpenAI(api_key=secret.value, base_url=url + "/v1").models.list()

    async def browser():    # which can only name subprotocols
        import websockets
        async with websockets.connect(url.replace("http", "ws") + "/v1/realtime?intent=transcription", subprotocols=[
                "realtime", "openai-insecure-api-key." + secret.value]) as ws:
            assert ws.subprotocol == "realtime"
            return json.loads(await ws.recv())
    assert asyncio.run(browser())["session"]["audio"]["input"]["turn_detection"] is None
    monkeypatch.setattr(time, "time", lambda now=time.time: now() + 61)
    with pytest.raises(Exception, match="401"):
        live(url, browser, secret.value)


def test_clients_take_turns(url, client, workers):
    """A long file of one client does not hold up the short one of another."""
    keys = Keys()
    keys.load()
    keys.clients["other"] = {"sha256": digest("sk-other"), "created": 0}
    keys.save()
    workers(delay=0.15)
    long = threading.Thread(target=lambda: client.audio.transcriptions.create(
        model="whisper-1", file=wav(np.tile(tone(10), 200))))
    long.start()
    until(lambda: POOL.files)
    started = time.monotonic()
    openai.OpenAI(api_key="sk-other", base_url=url + "/v1").audio.transcriptions.create(
        model="whisper-1", file=wav(tone(20)))
    assert time.monotonic() - started < 1 and POOL.files, "it waited for the long file"
    long.join()


def test_two_workers_share_a_file_by_speed(client, workers):
    fast, slow = workers(delay=0.05), workers(delay=0.25)
    answer = client.audio.transcriptions.create(model="whisper-1", file=wav(np.tile(tone(10), 300)))
    assert len(fast.batches) > 2 * len(slow.batches) > 0
    assert answer.text.count("pezzo") == sum(len(b) for w in (fast, slow) for b in w.batches)


def test_hung_worker(client, workers, monkeypatch):
    monkeypatch.setattr(config, "BATCH_TIMEOUT", 0.5)
    workers(delay=60)
    threading.Timer(0.3, workers).start()
    assert client.audio.transcriptions.create(model="whisper-1", file=wav(tone(2))).text == "pezzo di 2.0 secondi."
    assert "fake" in POOL.hung


def test_full_queue(client, monkeypatch):
    monkeypatch.setattr(config, "MAX_QUEUED_SECONDS", 5)
    with pytest.raises(openai.RateLimitError) as caught:
        client.audio.transcriptions.create(model="whisper-1", file=wav(tone(6)))
    assert caught.value.response.headers["retry-after"]


def test_live_goes_first(url, client, workers):
    """A partial does not wait behind a long file."""
    worker = workers(text=counted, delay=0.2)

    async def body(connection):
        await connection.session.update(session={"type": "transcription", "audio": {"input": {"turn_detection": None}}})
        await speak(connection, 3)
        await connection.input_audio_buffer.commit()
        return await collect(connection, COMPLETED)
    monkey = threading.Thread(target=lambda: client.audio.transcriptions.create(
        model="whisper-1", file=wav(np.tile(tone(10), 90))))
    monkey.start()
    time.sleep(0.5)
    live(url, body)
    assert POOL.files, "the file was done first"
    assert worker.batches
    monkey.join()


def test_nothing_is_written(url, client, workers, capfd):
    """No audio in temporary files, no text in the log."""
    workers()
    folder = tempfile.gettempdir()
    before = set(os.listdir(folder))
    client.audio.transcriptions.create(model="whisper-1", file=wav(tone(70)))
    assert set(os.listdir(folder)) <= before
    out, err = capfd.readouterr()
    assert not re.search("pezzo|sk-|worker-secret", out + err)

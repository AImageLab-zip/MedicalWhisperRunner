"""POST /v1/audio/transcriptions, WS /v1/realtime?intent=transcription, POST /v1/realtime/client_secrets,
GET /v1/models: OpenAI's API. /internal/worker is where the workers call in, /healthz is for monitoring.
Audio and text are never written or logged."""
import asyncio
import json
import secrets
import time
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from starlette.exceptions import HTTPException
from starlette.formparsers import MultiPartException, MultiPartParser

from . import audio, cluster, config, formats
from .dispatch import Dispatcher
from .errors import APIError
from .keys import Keys
from .realtime import Session, session_settings
from .settings import check_language, find_model

# Uploads stay in memory: Starlette would write those over 1 MB to a temporary file.
MultiPartParser.spool_max_size = config.MAX_UPLOAD_BYTES + 2**20

pools = {name: Dispatcher(model) for name, model in config.MODELS.items()}
supervisor = cluster.Supervisor(pools)
keys = Keys()
live_sessions: set[Session] = set()
STARTED = int(time.time())


@asynccontextmanager
async def lifespan(_app: FastAPI):
    tasks = [asyncio.create_task(supervisor.run()), *(asyncio.create_task(pool.watch()) for pool in pools.values())]
    yield
    for task in tasks:
        task.cancel()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.exception_handler(APIError)
async def api_error(_request: Request, error: APIError):
    return error.response()


@app.exception_handler(HTTPException)
async def http_error(_request: Request, error: HTTPException):
    return APIError(error.status_code, str(error.detail)).response()


@app.exception_handler(RequestValidationError)
async def invalid(_request: Request, _error: RequestValidationError):
    return APIError(400, "Invalid request.").response()


@app.exception_handler(Exception)
async def crash(_request: Request, _error: Exception):
    return APIError(500, "The server had an error.", type="server_error").response()


def bearer(connection: Request | WebSocket) -> str:
    scheme, _, key = connection.headers.get("authorization", "").partition(" ")
    return key.strip() if scheme.lower() == "bearer" else ""


UNAUTHORIZED = "Incorrect API key provided. Send it as 'Authorization: Bearer <key>'."


def authorize(request: Request) -> str:
    client = keys.client(bearer(request))
    if client is None:
        raise APIError(401, UNAUTHORIZED, code="invalid_api_key")
    return client


# --- models --------------------------------------------------------------------


def model_object(name: str) -> dict:
    return {"id": name, "object": "model", "created": STARTED, "owned_by": config.MODEL_NAMES[name].owner}


@app.get("/v1/models")
async def models(request: Request):
    authorize(request)
    return {"object": "list", "data": [model_object(name) for name in config.MODEL_NAMES]}


@app.get("/v1/models/{name:path}")
async def model(name: str, request: Request):
    authorize(request)
    find_model(name)
    return model_object(name)


# --- files ----------------------------------------------------------------------


async def read_form(request: Request) -> dict[str, list]:
    if not request.headers.get("content-type", "").startswith("multipart/form-data"):
        raise APIError(400, "Send the audio as multipart/form-data.")
    too_big = APIError(413, f"The file is larger than {config.MAX_UPLOAD_BYTES >> 20} MB.",
                       param="file", code="file_too_large")
    with suppress(ValueError):
        if int(request.headers.get("content-length", 0)) > config.MAX_UPLOAD_BYTES + 2**16:
            raise too_big
    received, receive = 0, request._receive

    async def counted():
        nonlocal received
        message = await receive()
        received += len(message.get("body", b""))
        if received > config.MAX_UPLOAD_BYTES + 2**16:
            raise too_big
        return message

    try:
        form = await Request(request.scope, counted).form(max_files=1, max_fields=100)
    except (MultiPartException, HTTPException) as error:
        raise APIError(400, f"Invalid form: {getattr(error, 'message', None) or error}") from None
    fields: dict[str, list] = {}
    for name, value in form.multi_items():
        fields.setdefault(name.removesuffix("[]"), []).append(value)
    return fields


@app.post("/v1/audio/transcriptions")
async def transcriptions(request: Request):
    client = authorize(request)
    fields = await read_form(request)

    def one(name: str, default=None):
        return fields.get(name, [default])[-1]

    chosen = find_model(one("model"))
    dispatcher = pools[chosen.id]
    upload = one("file")
    if not hasattr(upload, "read"):
        raise APIError(400, "The audio file is missing.", param="file")
    response_format = one("response_format", "json")
    if "keywords" in fields:
        raise APIError(400, "This model takes no keywords.", param="keywords", code="unsupported_parameter")
    if response_format == "diarized_json" or fields.keys() & {"known_speaker_names", "known_speaker_references"}:
        raise APIError(400, "This model does not label speakers.", param="response_format", code="unsupported_parameter")
    if response_format not in ("json", "text", "srt", "vtt", "verbose_json"):
        raise APIError(400, f"Unknown response_format '{response_format}'.", param="response_format")
    if "logprobs" in fields.get("include", []):
        raise APIError(400, "This model gives no log probabilities.", param="include", code="unsupported_parameter")
    granularities = set(fields.get("timestamp_granularities", []))
    if granularities - {"word", "segment"}:
        raise APIError(400, "timestamp_granularities are 'word' and 'segment'.", param="timestamp_granularities")
    if granularities and response_format != "verbose_json":
        raise APIError(400, "timestamp_granularities need response_format 'verbose_json'.",
                       param="timestamp_granularities")
    stream = str(one("stream", "false")).lower() == "true"
    if stream and response_format not in ("json", "text"):
        raise APIError(400, "Streaming needs response_format 'json' or 'text'.", param="stream")
    language = check_language(chosen, one("language"), fields.get("languages", []))

    samples = await asyncio.to_thread(audio.decode, await upload.read())
    await upload.close()
    if dispatcher.queued_seconds() + len(samples) / audio.RATE > config.MAX_QUEUED_SECONDS:
        raise APIError(429, "Too much audio is waiting. Try again later.", type="rate_limit_error",
                       code="rate_limit_exceeded")
    timed = response_format in ("srt", "vtt", "verbose_json")
    pieces = await asyncio.to_thread(audio.split, samples)
    tasks = [asyncio.create_task(dispatcher.transcribe(piece, language, words=timed, client=client))
             for _, piece in pieces]

    if stream:
        return StreamingResponse(events(tasks), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
    try:
        results = await unless_gone(request, tasks)
    finally:
        cancel(tasks)
    text = formats.join([r["text"] for r in results])
    words = [(w, round(a + start, 2), round(b + start, 2))
             for (start, _), r in zip(pieces, results) for w, a, b in r["words"]]
    match response_format:
        case "text":
            return PlainTextResponse(text + "\n")
        case "srt":
            return PlainTextResponse(formats.srt(formats.segments(words)))
        case "vtt":
            return PlainTextResponse(formats.vtt(formats.segments(words)))
        case "verbose_json":
            return formats.verbose(text, words, len(samples), language, granularities or {"segment"})
    return {"text": text, "usage": {"type": "duration", "seconds": round(len(samples) / audio.RATE, 2)}}


def cancel(tasks: list[asyncio.Task]) -> None:
    for task in tasks:
        task.cancel()


async def unless_gone(request: Request, tasks: list[asyncio.Task]) -> list[dict]:
    """The results, giving up as soon as the client does."""
    everything = asyncio.gather(*tasks)
    while True:
        done, _ = await asyncio.wait({everything}, timeout=1)
        if done:
            return everything.result()
        if await request.is_disconnected():
            everything.cancel()
            raise APIError(499, "The client closed the request.")


async def events(tasks: list[asyncio.Task]):
    """Server-sent events: the text of each piece as soon as those before it are out."""
    def event(body: dict) -> str:
        return f"data: {json.dumps(body, ensure_ascii=False)}\n\n"

    whole = ""
    try:
        for task in tasks:
            while not (await asyncio.wait({task}, timeout=15))[0]:
                yield ": waiting\n\n"       # keeps proxies from closing an idle connection
            text = task.result()["text"]
            if text:
                delta = formats.space(whole[-40:], text) + text
                whole += delta
                yield event({"type": "transcript.text.delta", "delta": delta})
        yield event({"type": "transcript.text.done", "text": whole})
    except APIError as error:
        yield event({"error": error.body()})
    finally:
        cancel(tasks)


# --- live speech --------------------------------------------------------------------


@app.post("/v1/realtime/client_secrets")
async def client_secrets(request: Request):
    client = authorize(request)
    try:
        body = json.loads(await request.body() or b"{}")
        seconds = (body.get("expires_after") or {}).get("seconds", 600)
        assert isinstance(seconds, int) and 10 <= seconds <= 7200
    except (ValueError, AttributeError, AssertionError):
        raise APIError(400, "'expires_after.seconds' is a whole number from 10 to 7200.", param="expires_after") from None
    settings = session_settings(body.get("session") or {"type": "transcription"})
    value, expires = keys.create_secret(client, seconds, settings)
    return {"value": value, "expires_at": expires,
            "session": {"id": "sess_" + secrets.token_hex(12), "object": "realtime.transcription_session",
                        "expires_at": 0, "include": None, **settings}}


@app.websocket("/v1/realtime")
async def realtime(ws: WebSocket):
    offered = [p.strip() for p in ws.headers.get("sec-websocket-protocol", "").split(",") if p.strip()]
    prefix = "openai-insecure-api-key."       # browsers cannot set headers
    key = bearer(ws) or next((p.removeprefix(prefix) for p in offered if p.startswith(prefix)), "")
    settings, client = None, keys.client(key)
    if client is None and (found := keys.secret(key)):
        client, settings = found
    try:
        if client is None:
            raise APIError(401, UNAUTHORIZED, code="invalid_api_key")
        if ws.query_params.get("intent") != "transcription":
            raise APIError(400, "Only transcription sessions are served: add ?intent=transcription.", param="intent")
        if asked := ws.query_params.get("model"):
            settings = session_settings({"audio": {"input": {"transcription": {
                "language": settings and settings["audio"]["input"]["transcription"]["language"],
                "model": find_model(asked).id}}}}, settings)
        if len(live_sessions) >= config.MAX_LIVE_SESSIONS:
            raise APIError(429, "Too many live sessions. Try again later.", type="rate_limit_error",
                           code="rate_limit_exceeded")
    except APIError as error:
        await ws.send_denial_response(error.response())
        return
    await ws.accept(subprotocol="realtime" if "realtime" in offered else None)
    session = Session(ws, pools, settings)
    live_sessions.add(session)
    try:
        await session.run()
    finally:
        live_sessions.discard(session)


# --- workers and monitoring ------------------------------------------------------------


@app.websocket("/internal/worker")
async def worker(ws: WebSocket):
    if not config.WORKER_TOKEN or not secrets.compare_digest(bearer(ws), config.WORKER_TOKEN):
        await ws.close(1008)
        return
    await ws.accept()
    pool = member = None
    try:
        info = json.loads(await asyncio.wait_for(ws.receive_text(), 30))
        pool = pools[info["model"]]
        member = pool.join(ws, info)
        while True:
            reply = json.loads(await ws.receive_text())
            if member.reply is not None and not member.reply.done():
                member.reply.set_result(reply)
    except (WebSocketDisconnect, RuntimeError, ValueError, KeyError, TimeoutError):
        pass
    finally:
        if member is not None:
            pool.leave(member)


@app.get("/healthz")
async def healthz():
    """200 while live speech can be transcribed. Public: it says nothing else."""
    ready = any(not w.stopping for w in pools[config.DEFAULT_MODEL].workers)
    return JSONResponse({"status": "ok" if ready else "unavailable"}, 200 if ready else 503)


@app.get("/internal/status")
async def status(request: Request):
    """For whoever runs the service (gateway/control.py): figures, never audio nor text."""
    if not config.WORKER_TOKEN or not secrets.compare_digest(bearer(request), config.WORKER_TOKEN):
        raise APIError(401, UNAUTHORIZED, code="invalid_api_key")
    now = time.monotonic()
    return {
        "paused": config.PAUSED.exists(), "cluster_error": supervisor.error,
        "cluster_checked_s_ago": supervisor.checked and round(time.time() - supervisor.checked),
        "live_sessions": len(live_sessions),
        "models": {name: {
            "state": supervisor.report.get(name, {}).get("state"),
            "reason": supervisor.report.get(name, {}).get("reason"),
            "next_try_s": supervisor.report.get(name, {}).get("next_try_s"),
            "jobs": supervisor.report.get(name, {}).get("jobs", {}),
            "waiting": {"live": len(pool.live), "files": len(pool.waiting_files()),
                        "audio_seconds": round(pool.queued_seconds()),
                        "expected_wait_s": [round(s, 1) for s in pool.expected_wait()]},
            "pieces_done_again": pool.retried,
            "workers": [{
                "job": w.job, "node": w.info.get("node"), "gpu": w.info.get("gpu"), "gpu_id": w.info.get("gpu_id"),
                "batch": len(w.batch or ()), "stopping": w.stopping, "connected_s": round(now - w.connected),
                "pieces": w.clips, "audio_seconds": round(w.audio_seconds), "busy_s": round(w.busy_seconds, 1),
                "audio_per_busy_s": round(w.audio_seconds / w.busy_seconds, 1) if w.busy_seconds else None,
            } for w in pool.workers]} for name, pool in pools.items()}}

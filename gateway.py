"""Public entry point of the service when the GPU work runs on the lab cluster.

Runs on the web host (no GPU). To a client it is the same service as server.py
plus webserver.py on one port: the page on /, the transcription WebSocket on
/ws and the load figures on /load. Behind it, this process:

  - copies the cluster part of this repository (server.py, cluster/, uv) to the
    cluster login node over SSH;
  - keeps one Slurm job running there (cluster/whisperctl.py ensure), and
    submits it again whenever it is gone;
  - holds an SSH tunnel to the job and relays /ws and /load through it.
"""
import asyncio
import hashlib
import io
import json
import os
import secrets
import shlex
import shutil
import stat
import tarfile
import tempfile
import urllib.request
from contextlib import asynccontextmanager, suppress
from pathlib import Path

import websockets
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, status
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from webserver import STATIC_DIR, render_index

load_dotenv()

APP_DIR = Path(__file__).parent
API_TOKEN = os.environ.get("WHISPER_API_TOKEN")
if not API_TOKEN:
    raise RuntimeError("WHISPER_API_TOKEN is not set (see .env.example).")

CLUSTER_SSH = os.environ["CLUSTER_SSH"]                      # user@login-node
CLUSTER_DIR = os.environ.get("CLUSTER_DIR", "medical-whisper")  # relative to the remote home
SSH_KEY = os.environ.get("CLUSTER_SSH_KEY", "/ssh/id_ed25519")
SSH_KNOWN_HOSTS = os.environ.get("CLUSTER_SSH_KNOWN_HOSTS", "/ssh/known_hosts")
GPU_TYPES = os.environ.get("WHISPER_GPU_TYPES", "rtx2080ti,gtx1080ti")
JOB_CPUS = os.environ.get("WHISPER_JOB_CPUS", "4")
JOB_MEM = os.environ.get("WHISPER_JOB_MEM", "16G")
TUNNEL_PORT = int(os.environ.get("GATEWAY_TUNNEL_PORT", "18000"))
POLL_READY, POLL_WAITING = 15, 5    # seconds between checks of the job

# Sent to the cluster. .env is generated below, bin/uv is this image's own uv.
CLUSTER_FILES = ["server.py", "pyproject.toml", "uv.lock", "cluster/job.sh", "cluster/whisperctl.py"]
# Settings of the backend that can be chosen in the gateway's .env.
BACKEND_ENV = ["WHISPER_API_TOKEN", "WHISPER_MODEL", "WHISPER_COMPUTE", "WHISPER_NUM_WORKERS"]

state = {"ready": False, "job": {"state": "UNKNOWN"}, "error": None}


def log(message: str) -> None:
    print(f"[gateway] {message}", flush=True)


# --- SSH -------------------------------------------------------------------

def ssh_base() -> list[str]:
    # ssh refuses a key that others can read, and a bind-mounted key keeps the
    # host's owner and ACLs: work from a private copy.
    key = Path(tempfile.gettempdir()) / "cluster_key"
    if not key.exists():
        key.touch(mode=stat.S_IRUSR | stat.S_IWUSR)
        key.write_bytes(Path(SSH_KEY).read_bytes())
    return ["ssh", "-i", str(key), "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
            "-o", f"UserKnownHostsFile={SSH_KNOWN_HOSTS}", "-o", "StrictHostKeyChecking=yes",
            "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3"]


async def ssh(command: str, stdin: bytes | None = None, timeout: float = 60) -> str:
    proc = await asyncio.create_subprocess_exec(
        *ssh_base(), CLUSTER_SSH, command,
        stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(proc.communicate(stdin), timeout)
    except asyncio.TimeoutError:
        proc.kill()
        raise RuntimeError(f"ssh timed out: {command[:60]}")
    if proc.returncode:
        raise RuntimeError(f"ssh failed ({proc.returncode}): {err.decode().strip()[-300:]}")
    return out.decode()


# --- the cluster part of the repository -------------------------------------

def build_payload() -> tuple[bytes, str]:
    """Tar of everything the cluster needs, and a revision that changes with it."""
    env = "".join(f"{k}={os.environ[k]}\n" for k in BACKEND_ENV if os.environ.get(k))
    members = {name: (APP_DIR / name).read_bytes() for name in CLUSTER_FILES}
    members[".env"] = env.encode()
    members["bin/uv"] = Path(shutil.which("uv")).read_bytes()
    digest = hashlib.sha256()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, data in sorted(members.items()):
            digest.update(name.encode() + b"\0" + data)
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o600 if name == ".env" else 0o700
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue(), digest.hexdigest()[:12]


async def sync_cluster(payload: bytes, rev: str) -> None:
    directory = shlex.quote(CLUSTER_DIR)
    if (await ssh(f"cat {directory}/.rev 2>/dev/null || true")).strip() == rev:
        return
    log(f"copying revision {rev} to {CLUSTER_SSH}:{CLUSTER_DIR}")
    await ssh(f"umask 077 && mkdir -p {directory} && cd {directory} && tar -xf - && echo {rev} > .rev",
              stdin=payload, timeout=300)


# --- tunnel to the job --------------------------------------------------------

class Tunnel:
    def __init__(self):
        self.proc = None
        self.target = None

    async def point_at(self, target: tuple[str, int] | None) -> None:
        alive = self.proc is not None and self.proc.returncode is None
        if target == self.target and (alive or target is None):
            return
        await self.close()
        if target is None:
            return
        host, port = target
        self.proc = await asyncio.create_subprocess_exec(
            *ssh_base(), "-N", "-o", "ExitOnForwardFailure=yes",
            "-L", f"127.0.0.1:{TUNNEL_PORT}:{host}:{port}", CLUSTER_SSH,
            stdin=asyncio.subprocess.DEVNULL)
        self.target = target
        log(f"tunnel to {host}:{port}")

    async def close(self) -> None:
        if self.proc is not None and self.proc.returncode is None:
            self.proc.terminate()
            with suppress(Exception):
                await asyncio.wait_for(self.proc.wait(), 5)
        self.proc = self.target = None


tunnel = Tunnel()


def fetch_backend_load() -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{TUNNEL_PORT}/load", timeout=5) as response:
        return json.load(response)


async def supervise() -> None:
    payload, rev = build_payload()
    ctl = (f"python3 {shlex.quote(CLUSTER_DIR)}/cluster/whisperctl.py ensure --rev {rev} "
           f"--gpu-types {shlex.quote(GPU_TYPES)} --cpus {shlex.quote(JOB_CPUS)} --mem {shlex.quote(JOB_MEM)}")
    seen = None
    while True:
        ready = False
        try:
            await sync_cluster(payload, rev)
            job = json.loads(await ssh(ctl))
            endpoint = job.get("endpoint")
            await tunnel.point_at((endpoint["host"], endpoint["port"]) if endpoint else None)
            if endpoint:
                with suppress(Exception):   # refused while the model is still loading
                    await asyncio.to_thread(fetch_backend_load)
                    ready = True
            state.update(job=job, error=None)
            summary = (job.get("state"), job.get("job"), job.get("gpu_type"), job.get("node"),
                       job.get("phase"), ready)
            if summary != seen:
                seen = summary
                log("job " + json.dumps(job) + (" ready" if ready else " not ready"))
        except Exception as error:   # the cluster or the network is away: keep trying
            state.update(error=str(error))
            log(f"error: {error}")
        state["ready"] = ready
        await asyncio.sleep(POLL_READY if ready else POLL_WAITING)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    task = asyncio.create_task(supervise())
    yield
    task.cancel()
    await tunnel.close()


app = FastAPI(lifespan=lifespan)


# --- the same endpoints as server.py and webserver.py ---------------------------

@app.get("/", response_class=HTMLResponse)
async def index():
    return render_index(api_port="")   # same origin: /ws is on this host and port


@app.get("/load")
async def load():
    if state["ready"]:
        with suppress(Exception):
            return await asyncio.to_thread(fetch_backend_load)
    return JSONResponse(gateway_status(), status_code=status.HTTP_503_SERVICE_UNAVAILABLE)


def gateway_status() -> dict:
    job = state["job"]
    return {"detail": "transcription backend not ready", "ready": state["ready"],
            "job_state": job.get("state"), "job_phase": "serving" if state["ready"] else job.get("phase"),
            "job_reason": job.get("reason"), "gpu_type": job.get("gpu_type"),
            "node": job.get("node"), "error": state["error"]}


@app.get("/status")
async def gateway_state():
    return gateway_status() | {"detail": "ready" if state["ready"] else "transcription backend not ready"}


@app.websocket("/ws")
async def websocket_relay(ws: WebSocket):
    if not secrets.compare_digest(ws.query_params.get("token", ""), API_TOKEN):
        await ws.close(code=status.WS_1008_POLICY_VIOLATION)
        return
    backend = None
    if state["ready"]:
        with suppress(Exception):
            backend = await websockets.connect(
                f"ws://127.0.0.1:{TUNNEL_PORT}/ws?{ws.url.query}", max_size=None, open_timeout=10)
    await ws.accept()
    if backend is None:
        await ws.close(code=status.WS_1013_TRY_AGAIN_LATER, reason="transcription backend is starting")
        return

    async def client_to_backend():
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                return
            data = message.get("bytes") if message.get("bytes") is not None else message.get("text")
            if data is not None:
                await backend.send(data)

    async def backend_to_client():
        async for message in backend:
            if isinstance(message, str):
                await ws.send_text(message)
            else:
                await ws.send_bytes(message)

    tasks = [asyncio.create_task(client_to_backend()), asyncio.create_task(backend_to_client())]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        with suppress(Exception):
            await backend.close()
        with suppress(Exception):   # no-op when the client is the one who left
            await ws.close(code=status.WS_1011_INTERNAL_ERROR if backend.close_code != 1000 else 1000)


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")

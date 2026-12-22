"""Keeps enough workers on the Slurm cluster, over SSH: one always, more while speech waits.

It copies the cluster's part of this repository to the login node (cluster/ctl.py says what is done
there) and only counts jobs: the workers themselves call in at /internal/worker."""
import asyncio
import hashlib
import io
import json
import os
import shlex
import stat
import tarfile
import tempfile
import time
from pathlib import Path

from . import config
from .dispatch import Dispatcher, log

ROOT = Path(__file__).resolve().parents[1]
CODE = ["pyproject.toml", "uv.lock", "cluster/job.sh", "cluster/ctl.py",
        "worker/__init__.py", "worker/engine.py", "worker/main.py", "worker/download.py"]

SSH = os.environ.get("CLUSTER_SSH", "")          # account@login-node; empty: no cluster, workers start by hand
BASE = os.environ.get("CLUSTER_BASE", "")
SSH_KEY = os.environ.get("CLUSTER_SSH_KEY", "/ssh/id_ed25519")
KNOWN_HOSTS = os.environ.get("CLUSTER_SSH_KNOWN_HOSTS", "/ssh/known_hosts")
SHARDS = int(config.number("WORKER_SHARDS", 6))
JOBS = {
    "job_name": os.environ.get("WORKER_JOB_NAME") or "whisper-worker",
    "partition": os.environ.get("WORKER_PARTITION") or "services",
    "gres": f"shard:{SHARDS}",
    "constraint": os.environ.get("WORKER_CONSTRAINT") or "",
    "cpus": int(config.number("WORKER_CPUS", 2)),
    "mem": os.environ.get("WORKER_MEM") or "8G",
    "time": os.environ.get("WORKER_TIME") or "7-00:00:00",
}
MIN_WORKERS, MAX_WORKERS = int(config.number("MIN_WORKERS", 1)), int(config.number("MAX_WORKERS", 4))
IDLE_SECONDS = config.number("EXTRA_WORKER_IDLE_MINUTES", 10) * 60
SLOW_LIVE, SLOW_FILES = config.number("SLOW_LIVE", 2), config.number("SLOW_FILES", 60)
"""Another worker starts when live speech has waited SLOW_LIVE seconds, or the audio in the queue is more
than SLOW_FILES seconds of work, in two checks in a row."""
CHECK_EVERY = config.number("CHECK_EVERY", 10)
RENEW_BEFORE = 900
"""A job's successor is submitted this many seconds before its time limit."""

state = {"summary": "off", "want": MIN_WORKERS}


async def ssh(command: str, stdin: bytes | None = None, timeout: float = 90) -> str:
    # ssh refuses a key that others can read, and a mounted one keeps its owner on the host.
    key = Path(tempfile.gettempdir()) / f"cluster-key-{os.getpid()}"
    if not key.exists():
        with open(os.open(key, os.O_WRONLY | os.O_CREAT, stat.S_IRUSR | stat.S_IWUSR), "wb") as file:
            file.write(Path(SSH_KEY).read_bytes())
    process = await asyncio.create_subprocess_exec(
        "ssh", "-i", str(key), "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
        "-o", f"UserKnownHostsFile={KNOWN_HOSTS}", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=10",
        "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3", SSH, command,
        stdin=asyncio.subprocess.DEVNULL if stdin is None else asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(process.communicate(stdin), timeout)
    except TimeoutError:
        raise RuntimeError("ssh timed out") from None
    finally:
        if process.returncode is None:
            process.kill()
    if process.returncode:
        raise RuntimeError(f"ssh ({process.returncode}): {err.decode(errors='replace').strip()[-300:]}")
    return out.decode()


def payload() -> tuple[bytes, str]:
    """A tar of the cluster's part, and a revision that changes with anything in it."""
    files = {name: (ROOT / name).read_bytes() for name in CODE}
    files["cluster.json"] = json.dumps(JOBS, indent=1).encode()
    files["worker.env"] = "".join(f"{name}={shlex.quote(value)}\n" for name, value in {
        "GATEWAY_URL": os.environ.get("WORKER_GATEWAY_URL", ""), "WORKER_TOKEN": config.WORKER_TOKEN,
        "WHISPER_ALLOWED_GPUS": os.environ.get("WORKER_ALLOWED_GPUS", ""), "WHISPER_SHARDS": str(SHARDS),
    }.items()).encode()
    digest, buffer = hashlib.sha256(), io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, data in sorted(files.items()):
            digest.update(f"{name}\0{len(data)}\0".encode() + data)
            entry = tarfile.TarInfo(name)
            entry.size, entry.mode = len(data), 0o600 if name == "worker.env" else 0o700
            tar.addfile(entry, io.BytesIO(data))
    return buffer.getvalue(), digest.hexdigest()[:12]


def another_needed(dispatcher: Dispatcher) -> bool:
    ready = [w for w in dispatcher.workers if not w.stopping]
    done = dispatcher.done
    speed = done["audio_seconds"] / done["busy_seconds"] if done["busy_seconds"] > 10 else 20.0
    waiting = sum(c.seconds for c in dispatcher.files)
    return bool(ready) and (dispatcher.oldest_live() > SLOW_LIVE or waiting / speed / len(ready) > SLOW_FILES)


async def supervise(dispatcher: Dispatcher) -> None:
    if not SSH:
        return
    content, rev = payload()
    code = f"{BASE}/code/{rev}"
    ctl = f"python3 {shlex.quote(code)}/cluster/ctl.py "
    copied, slow, said = False, 0, None
    while True:
        try:
            if not copied:
                there = await ssh(f"test -f {shlex.quote(code)}/copied && echo yes || true")
                if there.strip() != "yes":
                    log(f"copying revision {rev} to the cluster")
                    q, b = shlex.quote(code), shlex.quote(BASE)
                    await ssh(f"umask 077 && mkdir -p {q} {b}/bin {b}/logs && tar -xf - -C {q} && "
                              f"cp \"$(command -v uv)\" {b}/bin/uv.new && mv {b}/bin/uv.new {b}/bin/uv && "
                              f"touch {q}/copied", content)
                copied = True
            current = [w for w in dispatcher.workers if w.info.get("rev") == rev and not w.stopping]

            slow = slow + 1 if another_needed(dispatcher) else 0
            if slow >= 2 and state["want"] < MAX_WORKERS and len(current) >= state["want"]:
                state["want"] += 1
                slow = 0
                log(f"speech is waiting: {state['want']} workers wanted")

            # extras that have had nothing to do, the newest first
            for worker in sorted(current, key=lambda w: -w.connected)[:max(0, len(current) - MIN_WORKERS)]:
                if worker.batch is None and time.monotonic() - worker.idle_since > IDLE_SECONDS:
                    state["want"] = max(MIN_WORKERS, len(current) - 1)
                    await dispatcher.stop(worker, "idle")
                    break
            # jobs near their time limit, and those of an older revision, end once others have taken over
            leaving = [w for w in current if w.info.get("ends") and w.info["ends"] - time.time() < RENEW_BEFORE]
            staying = [w for w in current if w not in leaving and not w.stopping]
            if len(staying) >= MIN_WORKERS:
                for worker in dispatcher.workers:
                    if worker in leaving or worker.info.get("rev") != rev:
                        await dispatcher.stop(worker, "replaced")

            away = ",".join(w.job for w in dispatcher.workers if w in leaving or w.stopping)
            answer = json.loads(await ssh(f"{ctl} ensure --want {state['want']}" + (f" --leaving {away}" if away else "")))
            running = sum(j["state"] == "RUNNING" for j in answer["jobs"])
            state["summary"] = f"{answer['state']}: {running} running, {len(answer['jobs']) - running} waiting"
            # an extra that Slurm has no room for is not needed any more once the queue is empty
            pending = [j["job"] for j in answer["jobs"] if j["state"] == "PENDING"]
            if pending and current and state["want"] > MIN_WORKERS and not dispatcher.live and not dispatcher.files:
                state["want"] = max(MIN_WORKERS, len(current))
                await ssh(f"{ctl} cancel {' '.join(pending)}")
            if state["summary"] != said:
                said = state["summary"]
                log(f"cluster {said}" + (f" ({answer['reason']})" if answer.get("reason") else ""))
        except Exception as error:      # the cluster or the network is away: the workers there go on
            state["summary"] = "unreachable"
            if str(error) != said:
                said = str(error)
                log(f"cluster: {said}")
        await asyncio.sleep(CHECK_EVERY)

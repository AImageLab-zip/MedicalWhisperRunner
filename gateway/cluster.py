"""Keeps enough workers on the Slurm cluster, over SSH: one always, more while speech waits. Nothing else
submits jobs.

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
from .errors import unavailable

ROOT = Path(__file__).resolve().parents[1]
CODE = ["pyproject.toml", "uv.lock", "cluster/job.sh", "cluster/ctl.py",
        "worker/__init__.py", "worker/engine.py", "worker/main.py", "worker/download.py"]

SSH = os.environ.get("CLUSTER_SSH", "")          # account@login-node; empty: no cluster, workers start by hand
BASE = os.environ.get("CLUSTER_BASE", "")
SSH_KEY = os.environ.get("CLUSTER_SSH_KEY", "/ssh/id_ed25519")
KNOWN_HOSTS = os.environ.get("CLUSTER_SSH_KNOWN_HOSTS", "/ssh/known_hosts")
MAX_WORKERS = int(config.number("MAX_WORKERS", 4))
"""Of all models together."""
IDLE_SECONDS = config.number("EXTRA_WORKER_IDLE_MINUTES", 10) * 60
SLOW_LIVE, SLOW_FILES = config.number("SLOW_LIVE", 2), config.number("SLOW_FILES", 60)
"""A model gets another worker when the estimated wait of its live speech, or of its files, is longer than
this in two checks in a row. It loses one only after IDLE_SECONDS without work."""
CHECK_EVERY = config.number("CHECK_EVERY", 10)
RENEW_BEFORE = 900
"""A job's successor is submitted this many seconds before its time limit."""
STARTING, AWAY = config.number("WORKER_STARTING", 420), config.number("WORKER_AWAY", 120)
"""How long a running job's worker may take to call in, the first time and after it was here: network
trouble, or a new gateway, must not cost a healthy worker its life."""


def settings() -> dict:
    job = {
        "cpus": int(config.number("WORKER_CPUS", 2)), "mem": os.environ.get("WORKER_MEM") or "8G",
        "time": os.environ.get("WORKER_TIME") or "7-00:00:00",
        "constraint": os.environ.get("WORKER_CONSTRAINT") or ""}
    return {"name": os.environ.get("WORKER_JOB_NAME") or "whisper",
            "partition": os.environ.get("WORKER_PARTITION") or "services",
            "models": {model.id: job | {"shards": model.shards} for model in config.MODELS.values()}}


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
    files["cluster.json"] = json.dumps(settings(), indent=1).encode()
    files["worker.env"] = "".join(f"{name}={shlex.quote(value)}\n" for name, value in {
        "GATEWAY_URL": os.environ.get("WORKER_GATEWAY_URL", ""), "WORKER_TOKEN": config.WORKER_TOKEN,
        "WHISPER_ALLOWED_GPUS": os.environ.get("WORKER_ALLOWED_GPUS", ""),
    }.items()).encode()
    digest, buffer = hashlib.sha256(), io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, data in sorted(files.items()):
            digest.update(f"{name}\0{len(data)}\0".encode() + data)
            entry = tarfile.TarInfo(name)
            entry.size, entry.mode = len(data), 0o600 if name == "worker.env" else 0o700
            tar.addfile(entry, io.BytesIO(data))
    return buffer.getvalue(), digest.hexdigest()[:12]


class Supervisor:
    def __init__(self, pools: dict[str, Dispatcher]) -> None:
        self.pools = pools
        self.extra = {name: 0 for name in pools}        # workers beyond the minimum
        self.slow = {name: 0 for name in pools}
        self.lent: set[str] = set()                     # models that must give a worker up
        self.seen: dict[str, float] = {}                # running jobs whose worker is not here, since when
        self.known: set[str] = set()                    # jobs whose worker has been here
        self.report: dict = {}
        self.error: str | None = None if SSH else "no cluster is set"
        self.checked: float | None = None
        self.said: dict[str, str] = {}
        self.rev = ""

    def say(self, about: str, text: str) -> None:
        """Logs what is new."""
        if self.said.get(about) != text:
            self.said[about] = text
            if text:
                log(f"{about}: {text}")

    def wanted(self) -> dict[str, int]:
        """Jobs of each model: the minimum of all first, then the others in the models' order."""
        want, now = {}, time.monotonic()
        for name, pool in self.pools.items():
            least = pool.model.min_workers
            if not least and (pool.live or pool.files or any(w.batch for w in pool.workers)
                              or now - pool.last_request < IDLE_SECONDS):
                least = 1
            want[name] = least
        ending = {name: sum(0 < w.info.get("ends", 0) - time.time() < RENEW_BEFORE for w in self.current(pool))
                  for name, pool in self.pools.items()}
        for name, pool in self.pools.items():       # those found at work when the gateway starts count too
            self.extra[name] = max(self.extra[name], len(self.current(pool)) - ending[name] - want[name])
        for name, pool in self.pools.items():
            ready = self.current(pool)
            live, files = pool.expected_wait()
            self.slow[name] = self.slow[name] + 1 if ready and (live > SLOW_LIVE or files > SLOW_FILES) else 0
            if self.slow[name] < 2 or len(ready) < want[name] + self.extra[name]:
                continue
            if sum(want.values()) + sum(self.extra.values()) >= MAX_WORKERS:
                # an extra worker of a model that comes after this one makes room
                after = list(self.pools)[list(self.pools).index(name) + 1:]
                lender = next((n for n in reversed(after) if self.extra[n]), None)
                if lender is None:
                    continue
                self.extra[lender] -= 1
                self.lent.add(lender)
            self.extra[name] += 1
            self.slow[name] = 0
            log(f"{name}: speech is waiting, {want[name] + self.extra[name]} workers wanted")
        room = MAX_WORKERS
        for name in want:
            # one more for a moment: the successor of a job about to reach its time limit
            want[name] = min(room, want[name] + self.extra[name] + bool(ending[name]))
            room -= want[name]
        return want

    def current(self, pool: Dispatcher) -> list:
        return [w for w in pool.workers if w.info.get("rev") == self.rev and not w.stopping]

    async def let_go(self, name: str, pool: Dispatcher, want: int) -> None:
        """Ends workers that are not needed, each after the batch it has."""
        ready = self.current(pool)
        now = time.monotonic()
        ending = [w for w in ready if 0 < w.info.get("ends", 0) - time.time() < RENEW_BEFORE]
        if len(ready) - len(ending) >= max(1, want - bool(ending)):
            for worker in ending:
                await pool.stop(worker, "its time limit is near")
        if ready:
            for worker in pool.workers:
                if worker.info.get("rev") != self.rev:
                    await pool.stop(worker, "a new revision has taken over")
        ready = self.current(pool)
        if name in self.lent:
            self.lent.discard(name)
            if len(ready) > 1:
                await pool.stop(max(ready, key=lambda w: w.connected), "another model needs the card")
                return
        idle = [w for w in ready if w.batch is None and now - w.idle_since > IDLE_SECONDS]
        if idle and len(ready) > pool.model.min_workers and not pool.live and not pool.files:
            self.extra[name] = max(0, self.extra[name] - 1)
            await pool.stop(max(idle, key=lambda w: w.connected), "idle")

    def to_cancel(self, name: str, pool: Dispatcher, jobs: dict[str, dict]) -> tuple[list[str], list[str]]:
        """Jobs whose worker is not coming (back); and those waiting for a card nobody needs any more."""
        here = {w.job for w in pool.workers}
        self.known |= here
        out, queued, now = [], [], time.monotonic()
        for job, entry in jobs.items():
            if entry["mode"] != "worker" or entry.get("asked"):
                continue
            if job in here:
                self.seen.pop(job, None)
            elif job in pool.hung:
                out.append(job)
                log(f"{name}: job {job} hangs, cancelling it")
            elif entry["state"] == "RUNNING":
                since = self.seen.setdefault(job, now)
                if now - since > (AWAY if job in self.known else STARTING):
                    out.append(job)
                    log(f"{name}: job {job} runs and its worker is not here, cancelling it")
            elif entry["state"] == "PENDING" and (entry["rev"] != self.rev or pool.paused):
                queued.append(job)
        waiting = [j for j, e in jobs.items() if e["state"] == "PENDING" and e["mode"] == "worker"
                   and j not in here and j not in queued]
        if waiting and not pool.live and not pool.files and len(self.current(pool)) >= max(1, pool.model.min_workers):
            self.extra[name] = 0
            queued += waiting
        return out, queued

    async def check(self, ctl: str) -> None:
        paused = config.PAUSED.exists()
        self.say("service", "paused" if paused else "")
        for pool in self.pools.values():
            pool.paused = paused
            if paused:
                for clip in [*pool.live, *pool.waiting_files()]:
                    if not clip.done.done():
                        clip.done.set_exception(unavailable("The transcription service is paused for maintenance."))
                for worker in pool.workers:
                    await pool.stop(worker, "pause")
        want = {name: 0 for name in self.pools} if paused else self.wanted()
        cancel, unqueue = [], []
        for name, pool in self.pools.items():
            if not paused:
                await self.let_go(name, pool, want[name])
            jobs = self.report.get(name, {}).get("jobs", {})
            chosen, queued = self.to_cancel(name, pool, jobs)
            if paused:      # those that run and have not called in: they would do so for nothing
                here = {w.job for w in pool.workers}
                chosen += [j for j, e in jobs.items() if j not in here and j not in chosen and not e.get("asked")
                           and e["mode"] == "worker"]
            pool.hung.clear()
            cancel += chosen
            unqueue += queued
        connected = ",".join(w.job for pool in self.pools.values() for w in pool.workers)
        answer = json.loads(await ssh(f"{ctl} ensure {shlex.quote(json.dumps(want))} "
                                      f"--connected {shlex.quote(connected)} --cancel {shlex.quote(','.join(cancel))} "
                                      f"--unqueue {shlex.quote(','.join(unqueue))}"))
        if "error" in answer:
            raise RuntimeError(answer["error"])
        self.report, self.error, self.checked = answer["models"], None, time.time()
        for name, pool in self.pools.items():
            part = self.report[name]
            jobs = [e for e in part["jobs"].values() if e["mode"] == "worker"]
            running = sum(e["state"] == "RUNNING" for e in jobs)
            self.say(name, f"{part['state']}, {running} jobs running, {len(jobs) - running} not"
                           + (f" ({part['reason']})" if part["reason"] else ""))
            pool.why_none = {"FULL": " Every card is taken.", "INSTALLING": " It is being installed."}.get(
                part["state"], "")
            cards = [w.info.get("gpu_id") for w in pool.workers]
            twice = {c for c in cards if c and cards.count(c) > 1}
            self.say(name + " cards", "two workers share one card" if twice else "")

    async def run(self) -> None:
        if not SSH:
            while True:         # workers started by hand: only the pause counts
                for pool in self.pools.values():
                    pool.paused = config.PAUSED.exists()
                await asyncio.sleep(CHECK_EVERY)
        content, self.rev = payload()
        code, base = shlex.quote(f"{BASE}/code/{self.rev}"), shlex.quote(BASE)
        copied = False
        while True:
            try:
                if not copied:
                    if (await ssh(f"test -f {code}/copied && echo yes || true")).strip() != "yes":
                        log(f"copying revision {self.rev} to the cluster")
                        await ssh(f"umask 077 && mkdir -p {code} {base}/bin {base}/logs && tar -xf - -C {code} && "
                                  f"cp \"$(command -v uv)\" {base}/bin/uv.new && mv {base}/bin/uv.new {base}/bin/uv && "
                                  f"touch {code}/copied", content)
                    copied = True
                await self.check(f"python3 {code}/cluster/ctl.py")
            except Exception as error:      # the cluster or the network is away: the workers there go on
                self.error = f"{type(error).__name__}: {error}"
            self.say("cluster", self.error or "")
            await asyncio.sleep(CHECK_EVERY)

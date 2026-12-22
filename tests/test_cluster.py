"""The workers' jobs, with programs in place of ssh and Slurm: one job always, another when speech waits,
none too many, and no conclusions when Slurm does not answer."""
import hashlib
import json
import os
import socket
import stat
import subprocess
import sys
import textwrap
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import openai
import pytest

from test_api import tone, wav

HERE = Path(__file__).parent
KEY = "sk-test"
MODEL = "cohere-transcribe-2.0"
SLURM_DOWN = '''
    [ -f "$SLURM_FAKE/hang" ] && sleep 30
    [ -f "$SLURM_FAKE/error" ] && { echo "Unable to contact slurm controller" >&2; exit 1; }
'''
FAKES = {
    "ssh": '''exec bash -c "${@: -1}"''',      # here instead of on the login node
    "uv": "true",
    "squeue": SLURM_DOWN + '''
        [ -f "$SLURM_FAKE/empty" ] && exit 0
        for job in "$SLURM_FAKE"/*.job; do
            [ -f "$job" ] || continue
            . "$job"
            [ $pid = 0 ] && state=PENDING || state=RUNNING
            [ $pid = 0 ] || kill -0 $pid 2>/dev/null || { mv "$job" "${job%.job}.ended"; continue; }
            echo "$id|$state|$jobname|node|$tag|None"
        done''',
    "scontrol": SLURM_DOWN + '''
        id=${@: -1}
        if [ -f "$SLURM_FAKE/empty" ] || [ -f "$SLURM_FAKE/$id.forgotten" ]; then
            echo "slurm_load_jobs error: Invalid job id specified" >&2; exit 1
        fi
        if [ -f "$SLURM_FAKE/$id.job" ]; then echo "JobId=$id JobState=RUNNING"; else echo "JobId=$id JobState=FAILED"; fi''',
    "sbatch": '''
        echo "$(date +%s.%N) $@" >> "$SLURM_FAKE/calls"
        [ -f "$SLURM_FAKE/refuse" ] && { echo "invalid partition specified" >&2; exit 1; }
        while [ $# -gt 1 ]; do [ "$1" = -J ] && name=$2; [ "$1" = --comment ] && tag=$2; shift; done
        id=$(( $(cat "$SLURM_FAKE/last" 2>/dev/null || echo 100) + 1 )); echo $id > "$SLURM_FAKE/last"
        if [ "$1" = install ]; then touch "$WHISPER_CODE/installed-$WHISPER_MODEL"; echo $id; exit; fi
        pid=0
        if [ -f "$SLURM_FAKE/crash" ]; then echo $id; exit; fi
        if [ ! -f "$SLURM_FAKE/full" ]; then
            set -a; . "$WHISPER_CODE/worker.env"; set +a
            SLURM_JOB_ID=$id WHISPER_REV=${WHISPER_CODE##*/} setsid "$PYTHON" "$TESTS/fake_worker.py" >/dev/null 2>&1 &
            pid=$!
        fi
        echo "id=$id jobname=$name tag=$tag pid=$pid" > "$SLURM_FAKE/$id.job"
        [ -f "$SLURM_FAKE/noanswer" ] && { rm "$SLURM_FAKE/noanswer"; sleep 30; }
        echo $id''',
    "scancel": '''
        [ "$1" = --state=PENDING ] && { shift; . "$SLURM_FAKE/$1.job"; [ $pid = 0 ] || exit 0; }
        echo "$1" >> "$SLURM_FAKE/cancelled"
        . "$SLURM_FAKE/$1.job"; [ $pid = 0 ] || kill -9 $pid; mv "$SLURM_FAKE/$1.job" "$SLURM_FAKE/$1.ended"''',
}


class Cluster:
    def __init__(self, folder: Path) -> None:
        self.folder, self.slurm, self.log = folder, folder / "slurm", folder / "gateway.log"
        self.slurm.mkdir()
        for name, body in FAKES.items():
            path = folder / "bin" / name
            path.parent.mkdir(exist_ok=True)
            path.write_text("#!/bin/bash\n" + textwrap.dedent(body) + "\n")
            path.chmod(path.stat().st_mode | stat.S_IXUSR)
        (folder / "key").write_text("not a key")
        (folder / "keys.json").write_text(json.dumps(
            {"tester": {"sha256": hashlib.sha256(KEY.encode()).hexdigest(), "created": 0}}))
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.env = os.environ | {
            "PATH": f"{folder}/bin:{os.environ['PATH']}", "SLURM_FAKE": str(self.slurm), "PYTHON": sys.executable,
            "TESTS": str(HERE), "KEYS_FILE": str(folder / "keys.json"), "WORKER_TOKEN": "t",
            "CLUSTER_SSH": "fake@login", "CLUSTER_BASE": str(folder / "base"), "CLUSTER_SSH_KEY": str(folder / "key"),
            "WORKER_GATEWAY_URL": f"ws://127.0.0.1:{self.port}/internal/worker", "CHECK_EVERY": "0.3",
            "SLOW_FILES": "8", "CTL_BACKFILL": "1", "BATCH_TIMEOUT": "4", "EXTRA_WORKER_IDLE_MINUTES": "0.03", "MAX_WORKERS": "3", "MAX_BATCH_CLIPS": "1",
            "CTL_COMMAND_TIMEOUT": "1", "CTL_UNSURE": "4", "CTL_FIRST_WAIT": "1", "WORKER_AWAY": "4",
            "NO_WORKER_TIMEOUT": "30", "PYTHONUNBUFFERED": "1"}
        self.start()

    def start(self) -> None:
        self.server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "gateway.app:app", "--port", str(self.port), "--log-level", "warning"],
            cwd=HERE.parent, env=self.env, stdout=open(self.log, "a"), stderr=subprocess.STDOUT)

    def stop(self) -> None:
        self.server.terminate()
        self.server.wait()

    def mode(self, name: str, on: bool = True) -> None:
        (self.slurm / name).touch() if on else (self.slurm / name).unlink()

    def status(self) -> dict:
        try:
            with urllib.request.urlopen(urllib.request.Request(
                    self.url + "/internal/status", headers={"Authorization": "Bearer t"})) as answer:
                body = json.load(answer)
                return body | body["models"][MODEL]
        except OSError:
            return {"workers": [], "jobs": {}, "state": None, "cluster_error": None}

    def workers(self) -> list[str]:
        return [w["job"] for w in self.status()["workers"] if not w["stopping"]]

    def until(self, condition, seconds=20) -> float:
        started = time.monotonic()
        while not condition():
            assert time.monotonic() - started < seconds, f"{self.log.read_text()}\n{self.status()}"
            time.sleep(0.05)
        return time.monotonic() - started

    def submitted(self) -> int:
        """Worker jobs so far."""
        return sum(" worker:" in line for line in (self.slurm / "calls").read_text().splitlines())

    def cancelled(self) -> list[str]:
        path = self.slurm / "cancelled"
        return path.read_text().split() if path.exists() else []

    def kill(self, job: str) -> None:
        subprocess.run(["scancel", job], env=self.env, check=True)
        (self.slurm / "cancelled").unlink()

    def transcribe(self, seconds: int) -> threading.Thread:
        client = openai.OpenAI(api_key=KEY, base_url=self.url + "/v1", max_retries=0)

        def work():
            thread.text = client.audio.transcriptions.create(
                model="whisper-1", file=wav(np.tile(tone(10), seconds // 10))).text
        thread = threading.Thread(target=work)
        thread.text = None
        thread.start()
        return thread


@pytest.fixture
def cluster(tmp_path):
    cluster = Cluster(tmp_path)
    cluster.until(lambda: len(cluster.workers()) == 1)
    yield cluster
    cluster.stop()
    for job in cluster.slurm.glob("*.job"):
        pid = job.read_text().split("pid=")[1].strip()
        if pid != "0":
            subprocess.run(["kill", "-9", pid], stderr=subprocess.DEVNULL)


def test_job_killed_at_work(cluster):
    call = cluster.slurm / "calls"
    assert "--gres=shard:6" in call.read_text() and "-p services" in call.read_text() and "--time=" in call.read_text()
    first, = cluster.workers()
    request = cluster.transcribe(120)
    time.sleep(1)
    cluster.kill(first)
    cluster.until(lambda: cluster.workers() not in ([], [first]), 8)
    request.join()
    assert request.text and request.text.count("pezzo") >= 5     # nothing lost
    assert cluster.submitted() == 2


def test_more_under_load_and_fewer_after(cluster):
    request = cluster.transcribe(1200)
    cluster.until(lambda: len(cluster.workers()) >= 2)
    request.join()
    assert request.text.count("pezzo") >= 40
    cluster.until(lambda: len(cluster.workers()) == 1)
    time.sleep(2.5)
    assert len(cluster.workers()) == 1 and "lost" not in cluster.log.read_text()


@pytest.mark.parametrize("trouble", ["empty", "error", "hang"])
def test_slurm_not_answering_changes_nothing(cluster, trouble):
    first = cluster.workers()
    cluster.mode(trouble)
    time.sleep(9)       # twice as long as a missing job has to be missing
    request = cluster.transcribe(20)
    request.join()
    assert request.text
    if trouble != "empty":
        assert cluster.status()["cluster_error"]
    cluster.mode(trouble, False)
    time.sleep(2)
    assert cluster.workers() == first and cluster.submitted() == 1 and not cluster.cancelled()
    assert cluster.status()["cluster_error"] is None


def test_gateway_restarts(cluster):
    first = cluster.workers()
    cluster.stop()
    time.sleep(1)
    cluster.start()
    cluster.until(lambda: cluster.workers() == first)
    time.sleep(5)
    assert cluster.workers() == first and cluster.submitted() == 1 and not cluster.cancelled()


def test_no_card_free(cluster):
    """The job waits in Slurm's queue, once."""
    cluster.mode("full")
    cluster.kill(cluster.workers()[0])
    cluster.until(lambda: cluster.status()["state"] == "FULL")
    time.sleep(3)
    assert cluster.submitted() == 2


def test_jobs_that_keep_dying(cluster):
    """Longer and longer waits, a reason to read, and it recovers by itself."""
    cluster.mode("crash")
    cluster.kill(cluster.workers()[0])
    cluster.until(lambda: cluster.status()["state"] == "WAITING" and cluster.submitted() >= 4)
    assert "ended: FAILED" in cluster.status()["reason"]
    times = [float(line.split()[0]) for line in (cluster.slurm / "calls").read_text().splitlines()
             if " worker:" in line][1:]
    gaps = np.diff(times)
    assert gaps[-1] > 1.4 * gaps[0]
    cluster.mode("crash", False)
    cluster.until(lambda: len(cluster.workers()) == 1)


def test_partition_gone(cluster):
    cluster.mode("refuse")
    cluster.kill(cluster.workers()[0])
    cluster.until(lambda: "invalid partition" in (cluster.status()["reason"] or ""))
    cluster.mode("refuse", False)
    cluster.until(lambda: len(cluster.workers()) == 1)


def test_submission_without_an_answer(cluster):
    """The job was created all the same: it is found, not doubled."""
    cluster.mode("noanswer")
    cluster.kill(cluster.workers()[0])
    cluster.until(lambda: len(cluster.workers()) == 1)
    time.sleep(6)
    assert cluster.submitted() == 2 and len(cluster.workers()) == 1


def test_running_without_its_worker(cluster):
    """Its process is there and does not call in: cancelled, after a while, and replaced."""
    first, = cluster.workers()
    pid = (cluster.slurm / f"{first}.job").read_text().split("pid=")[1].strip()
    subprocess.run(["kill", "-STOP", pid], check=True)
    request = cluster.transcribe(20)
    cluster.until(lambda: cluster.workers() not in ([], [first]), 90)
    request.join()
    assert request.text and cluster.cancelled() == [first]


def test_pause(cluster):
    (cluster.folder / "paused").touch()
    cluster.until(lambda: not cluster.workers() and not cluster.status()["jobs"])
    with pytest.raises(openai.InternalServerError, match="paused"):
        openai.OpenAI(api_key=KEY, base_url=cluster.url + "/v1", max_retries=0).audio.transcriptions.create(
            model="whisper-1", file=wav(tone(1)))
    time.sleep(2)
    assert cluster.submitted() == 1
    (cluster.folder / "paused").unlink()
    cluster.until(lambda: len(cluster.workers()) == 1)

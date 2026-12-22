"""The workers' jobs, with programs in place of ssh and Slurm: one always there, another when speech
waits, none too many."""
import os
import stat
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import openai
import pytest

HERE = Path(__file__).parent
KEY = "sk-test"
FAKES = {
    # runs the command here instead of on the login node
    "ssh": '''exec bash -c "${@: -1}"''',
    "uv": "true",
    "squeue": '''
        while [ $# -gt 0 ]; do [ "$1" = -n ] && name=$2; shift; done
        for job in "$SLURM_FAKE"/*.job; do
            [ -f "$job" ] || continue
            . "$job"
            [ "$name" = "$jobname" ] || continue
            [ "$pid" = 0 ] || kill -0 $pid 2>/dev/null || { rm "$job"; continue; }
            [ "$pid" = 0 ] && state=PENDING || state=RUNNING
            echo "$id|$state|node|$rev|0:10|None"
        done''',
    "sbatch": '''
        echo "$@" >> "$SLURM_FAKE/calls"
        while [ $# -gt 1 ]; do [ "$1" = -J ] && name=$2; [ "$1" = --comment ] && rev=$2; shift; done
        id=$(( $(cat "$SLURM_FAKE/last" 2>/dev/null || echo 100) + 1 )); echo $id > "$SLURM_FAKE/last"
        if [ "$1" = install ]; then touch "$WHISPER_CODE/installed"; echo $id; exit; fi
        pid=0
        if [ ! -f "$SLURM_FAKE/full" ]; then
            set -a; . "$WHISPER_CODE/worker.env"; set +a
            SLURM_JOB_ID=$id WHISPER_REV=$rev setsid "$PYTHON" "$TESTS/fake_worker.py" >/dev/null 2>&1 &
            pid=$!
        fi
        echo "id=$id jobname=$name rev=$rev pid=$pid" > "$SLURM_FAKE/$id.job"
        echo $id''',
    "scancel": '''for id; do . "$SLURM_FAKE/$id.job" && { [ $pid = 0 ] || kill $pid; }; rm "$SLURM_FAKE/$id.job"; done''',
}


@pytest.fixture
def cluster(tmp_path):
    """(url, folder of the fake Slurm, the gateway's log)"""
    for name, body in FAKES.items():
        path = tmp_path / "bin" / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("#!/bin/bash\n" + textwrap.dedent(body) + "\n")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
    slurm = tmp_path / "slurm"
    slurm.mkdir()
    (tmp_path / "key").write_text("not a key")
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = os.environ | {
        "PATH": f"{tmp_path}/bin:{os.environ['PATH']}", "SLURM_FAKE": str(slurm), "PYTHON": sys.executable,
        "TESTS": str(HERE), "KEYS_FILE": str(tmp_path / "keys.json"), "WORKER_TOKEN": "t",
        "CLUSTER_SSH": "fake@login", "CLUSTER_BASE": str(tmp_path / "base"), "CLUSTER_SSH_KEY": str(tmp_path / "key"),
        "WORKER_GATEWAY_URL": f"ws://127.0.0.1:{port}/internal/worker", "CHECK_EVERY": "0.3", "SLOW_FILES": "3",
        "EXTRA_WORKER_IDLE_MINUTES": "0.03", "MAX_WORKERS": "3", "MAX_BATCH_CLIPS": "1", "PYTHONUNBUFFERED": "1"}
    import hashlib, json    # noqa: E401
    (tmp_path / "keys.json").write_text(json.dumps(
        {"tester": {"sha256": hashlib.sha256(KEY.encode()).hexdigest(), "created": 0}}))
    log = tmp_path / "gateway.log"
    with open(log, "w") as out:
        server = subprocess.Popen([sys.executable, "-m", "uvicorn", "gateway.app:app", "--port", str(port),
                                   "--log-level", "warning"], cwd=HERE.parent, env=env, stdout=out, stderr=out)
    yield f"http://127.0.0.1:{port}", slurm, log
    server.terminate()
    server.wait()
    for job in slurm.glob("*.job"):
        fields = dict(f.split("=") for f in job.read_text().split())
        if fields["pid"] != "0":
            subprocess.run(["kill", fields["pid"]], stderr=subprocess.DEVNULL)


def health(url):
    import urllib.error
    import urllib.request
    try:
        with urllib.request.urlopen(url + "/healthz") as answer:
            return __import__("json").load(answer)
    except urllib.error.HTTPError as error:
        return __import__("json").load(error)
    except OSError:
        return {"workers": 0, "cluster": ""}


def until(condition, log, seconds=20):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, log.read_text()
        time.sleep(0.05)


def test_one_worker_replaced_when_it_dies_more_under_load(cluster):
    url, slurm, log = cluster
    until(lambda: health(url)["workers"] == 1, log)
    calls = (slurm / "calls").read_text().splitlines()
    assert len(calls) == 2 and "install" in calls[0]
    assert "--gres=shard:6" in calls[1] and "-p services" in calls[1] and "--time=" in calls[1]

    job, = slurm.glob("*.job")
    subprocess.run(["kill", "-9", dict(f.split("=") for f in job.read_text().split())["pid"]], check=True)
    until(lambda: health(url)["workers"] == 0, log)
    until(lambda: health(url)["workers"] == 1, log)

    from test_api import tone, wav
    import numpy as np
    client = openai.OpenAI(api_key=KEY, base_url=url + "/v1", max_retries=0)
    import threading
    request = threading.Thread(target=lambda: client.audio.transcriptions.create(
        model="whisper-1", file=wav(np.tile(tone(10), 120))))
    request.start()
    until(lambda: health(url)["workers"] >= 2, log)
    request.join()
    until(lambda: health(url)["workers"] == 1, log)     # the extras were idle
    time.sleep(1)
    assert health(url)["workers"] == 1 and "lost" not in log.read_text()


def test_no_room_and_no_loop(cluster):
    """With no card free the job waits in the queue, once; jobs that keep dying are not resubmitted for ever."""
    url, slurm, log = cluster
    until(lambda: health(url)["workers"] == 1, log)
    (slurm / "full").touch()
    job, = slurm.glob("*.job")
    subprocess.run(["scancel", job.stem], check=True, env=os.environ | {
        "PATH": f"{slurm.parent}/bin:{os.environ['PATH']}", "SLURM_FAKE": str(slurm)})
    until(lambda: "1 waiting" in health(url)["cluster"], log)
    time.sleep(1.5)
    assert len(list(slurm.glob("*.job"))) == 1
    for _ in range(6):
        for job in slurm.glob("*.job"):
            job.unlink()
        time.sleep(0.8)
    assert "BACKOFF" in health(url)["cluster"]
    assert len((slurm / "calls").read_text().splitlines()) <= 5

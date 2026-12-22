#!/usr/bin/env python3
"""Keeps the workers' Slurm jobs. Runs on the cluster's login node as the service account, called over
SSH by the gateway, which also copies it there. Only the standard library: the node has nothing else.

    ctl.py ensure --want N [--leaving JOB,JOB]     submits what is missing of N workers
    ctl.py cancel JOB...                           takes extra workers still waiting out of the queue
    ctl.py stop                                    ends every worker

Settings come from cluster.json, beside this directory. Prints one JSON line."""
import argparse
import getpass
import json
import os
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
BASE = CODE.parents[1]                  # <base>/code/<revision>/cluster/ctl.py
CONFIG = json.loads((CODE / "cluster.json").read_text())
NAME = CONFIG["job_name"]
MAX_SUBMITS, WINDOW = 4, 900
"""Jobs that keep dying are not submitted in a tight loop."""


def run(*command: str) -> str:
    done = subprocess.run(command, capture_output=True, text=True, timeout=30)
    if done.returncode:
        sys.exit(f"{command[0]}: {done.stderr.strip()[-300:]}")
    return done.stdout


def jobs(name: str) -> list[dict]:
    out = run("squeue", "-h", "-u", getpass.getuser(), "-n", name, "-t", "PENDING,CONFIGURING,RUNNING",
              "-S", "i", "-o", "%i|%T|%N|%k|%M|%r")
    keys = ("job", "state", "node", "rev", "time", "reason")
    return [dict(zip(keys, line.split("|", 5))) for line in out.splitlines()]


def submit(name: str, mode: str, *options: str) -> str:
    environment = {**os.environ, "WHISPER_BASE": str(BASE), "WHISPER_CODE": str(CODE)}
    command = ["sbatch", "--parsable", "-J", name, "-p", CONFIG["partition"], "--comment", CODE.name, "-n", "1",
               "-o", str(BASE / "logs" / f"{mode}-%j.log"), "--chdir", str(CODE), *options,
               str(CODE / "cluster" / "job.sh"), mode]
    done = subprocess.run(command, capture_output=True, text=True, env=environment, timeout=30)
    if done.returncode:
        sys.exit(f"sbatch: {done.stderr.strip()[-300:]}")
    return done.stdout.strip().split(";")[0]


def allowed_now(mode: str) -> bool:
    """Counts this submission, unless there were too many lately."""
    path = BASE / f"submissions-{mode}"
    try:
        times = [t for t in map(float, path.read_text().split()) if time.time() - t < WINDOW]
    except (OSError, ValueError):
        times = []
    if len(times) >= MAX_SUBMITS:
        return False
    path.write_text("\n".join(map(str, times + [time.time()])))
    return True


def tidy() -> None:
    """Logs older than two weeks."""
    for path in (BASE / "logs").glob("*.log"):
        if time.time() - path.stat().st_mtime > 14 * 86400:
            path.unlink(missing_ok=True)


def ensure(want: int, leaving: set[str]) -> dict:
    (BASE / "logs").mkdir(exist_ok=True)
    if not (CODE / "installed").exists():
        installing = jobs(NAME + "-install")
        if not installing:
            if not allowed_now("install"):
                return {"state": "BACKOFF", "jobs": [], "reason": "the installation keeps failing: see logs/install-*"}
            submit(NAME + "-install", "install", "-c", "4", "--mem=8G", "--time=60")
        return {"state": "INSTALLING", "jobs": []}
    live = jobs(NAME)
    mine = [j for j in live if j["rev"] == CODE.name and j["job"] not in leaving]
    state = "OK"
    if len(mine) < want:        # one at a time: the next call sees whether this one was enough
        if allowed_now("worker"):
            tidy()
            options = ["--gres=" + CONFIG["gres"], "-c", str(CONFIG["cpus"]), "--mem=" + CONFIG["mem"],
                       "--time=" + CONFIG["time"], "--signal=B:TERM@120"]
            if CONFIG.get("constraint"):
                options.append("--constraint=" + CONFIG["constraint"])
            submit(NAME, "worker", *options)
            state = "SUBMITTED"
        else:
            state = "BACKOFF"
    return {"state": state, "jobs": jobs(NAME)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("ensure")
    command.add_argument("--want", type=int, required=True)
    command.add_argument("--leaving", default="")
    commands.add_parser("cancel").add_argument("jobs", nargs="+")
    commands.add_parser("stop")
    args = parser.parse_args()
    if args.command == "ensure":
        result = ensure(args.want, set(args.leaving.split(",")) - {""})
    else:
        mine = {j["job"] for j in jobs(NAME)}
        chosen = mine if args.command == "stop" else mine & set(args.jobs)
        if chosen:
            run("scancel", *sorted(chosen))
        result = {"state": "OK", "jobs": jobs(NAME)}
    print(json.dumps(result))


if __name__ == "__main__":
    main()

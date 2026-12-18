#!/usr/bin/env python3
"""Control the Slurm job that runs the transcription backend on the lab cluster.

Runs on the cluster login node as the service user, called over SSH by
gateway.py (which also copies this file there). Standard library only: the
login node has nothing but the system Python.

  whisperctl.py ensure --rev REV [--gpu-types rtx2080ti,gtx1080ti]
  whisperctl.py status
  whisperctl.py stop

Every command prints one JSON line describing the job.
"""
import argparse
import getpass
import json
import re
import subprocess
import sys
import time
from pathlib import Path

# The only GPU models the service may ever run on. --gpu-types can narrow or
# reorder this list, never extend it. server.py checks the actual card again
# (WHISPER_ALLOWED_GPUS, set in job.sh) before it loads the model.
ALLOWED_GPU_TYPES = ("rtx2080ti", "gtx1080ti")

JOB_NAME = "medical-whisper"
BASE = Path(__file__).resolve().parent.parent
RUN = BASE / "run"
LIVE_STATES = {"PENDING", "CONFIGURING", "RUNNING"}
# A job that keeps dying is not submitted in a tight loop: at most MAX_SUBMITS
# in any SUBMIT_WINDOW seconds, then one every SUBMIT_WINDOW / MAX_SUBMITS.
MAX_SUBMITS, SUBMIT_WINDOW = 3, 900
SUBMITS = RUN / "submissions"


def run(*cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def my_jobs():
    out = run("squeue", "-h", "-u", getpass.getuser(), "-n", JOB_NAME,
              "-S", "i", "-o", "%i|%T|%N|%b|%k|%r")
    jobs = []
    for line in out.splitlines():
        job_id, state, node, tres, comment, reason = line.split("|", 5)
        gpu = re.search(r"gpu:([a-z0-9]+)", tres)
        jobs.append({"job": job_id, "state": state, "node": node, "rev": comment,
                     "gpu_type": gpu.group(1) if gpu else None, "reason": reason})
    return jobs


def free_gpus():
    """{gpu type: free units} over the nodes that can start a job right now."""
    out = run("sinfo", "-h", "-N", "-p", "all", "-O", "StateCompact:20,Gres:120,GresUsed:200")
    free = {}
    for line in out.splitlines():
        state, gres, used = (line.split() + ["", ""])[:3]
        if state.rstrip("*~#!%$@^-+") not in ("idle", "mix"):
            continue
        used_by_type = {t: int(n) for t, n in re.findall(r"gpu:([a-z0-9]+):(\d+)", used)}
        for gpu_type, total in re.findall(r"gpu:([a-z0-9]+):(\d+)", gres):
            free[gpu_type] = free.get(gpu_type, 0) + int(total) - used_by_type.get(gpu_type, 0)
    return free


def pick_type(types, free):
    """First preferred type with a free GPU; else the first one some node has."""
    for gpu_type in types:
        if free.get(gpu_type, 0) > 0:
            return gpu_type
    for gpu_type in types:
        if gpu_type in free:
            return gpu_type
    return types[0]


def recent_submits():
    try:
        times = [float(t) for t in SUBMITS.read_text().split()]
    except (OSError, ValueError):
        return []
    return [t for t in times if time.time() - t < SUBMIT_WINDOW]


def submit(gpu_type, rev, cpus, mem):
    RUN.mkdir(exist_ok=True)
    recent = recent_submits()
    if len(recent) >= MAX_SUBMITS:
        wait = int(SUBMIT_WINDOW - (time.time() - recent[0]))
        return {"state": "BACKOFF", "gpu_type": gpu_type,
                "reason": f"{len(recent)} jobs ended in the last {SUBMIT_WINDOW // 60} minutes; "
                          f"next try in {wait}s. See the newest run/job-*.log"}
    SUBMITS.write_text("".join(f"{t}\n" for t in recent + [time.time()]))
    job_id = run("sbatch", "--parsable", "-J", JOB_NAME, "--comment", rev,
                 f"--gres=gpu:{gpu_type}:1", "-c", str(cpus), f"--mem={mem}",
                 "-o", str(RUN / "job-%j.log"), "--chdir", str(BASE),
                 str(BASE / "cluster" / "job.sh")).strip().split(";")[0]
    return {"job": job_id, "state": "PENDING", "node": "", "rev": rev,
            "gpu_type": gpu_type, "reason": "submitted"}


def cancel(jobs):
    if jobs:
        run("scancel", *[j["job"] for j in jobs])


def describe(job):
    if job is None:
        return {"state": "NONE"}
    info = dict(job)
    for key in ("endpoint", "phase"):
        path = RUN / f"{key}-{job['job']}"
        if path.exists():
            text = path.read_text().strip()
            info[key] = json.loads(text) if key == "endpoint" else text
    if job["state"] != "RUNNING":
        info.pop("endpoint", None)
    return info


def tidy(live_ids):
    """Drop run/ files of jobs that ended more than a week ago."""
    if not RUN.is_dir():
        return
    for path in RUN.iterdir():
        job_id = re.search(r"-(\d+)(\.log)?$", path.name)
        if job_id and job_id.group(1) not in live_ids and time.time() - path.stat().st_mtime > 7 * 86400:
            path.unlink(missing_ok=True)


def ensure(args):
    types = [t for t in args.gpu_types.split(",") if t]
    bad = [t for t in types if t not in ALLOWED_GPU_TYPES]
    if bad or not types:
        sys.exit(f"gpu types must be among {', '.join(ALLOWED_GPU_TYPES)}; got {args.gpu_types!r}")

    live = [j for j in my_jobs() if j["state"] in LIVE_STATES]
    # A job from other code or another token, or on a type no longer wanted, goes.
    stale = [j for j in live if j["rev"] != args.rev or j["gpu_type"] not in types]
    cancel(stale)
    live = [j for j in live if j not in stale]
    # One job only: prefer the one already running.
    live.sort(key=lambda j: j["state"] != "RUNNING")
    cancel(live[1:])
    job = live[0] if live else None

    free = free_gpus()
    if job and job["state"] == "PENDING" and free.get(job["gpu_type"], 0) == 0:
        other = pick_type(types, free)
        if free.get(other, 0) > 0:      # waiting for one model while another is free
            cancel([job])
            job = None
    if job is None:
        job = submit(pick_type(types, free), args.rev, args.cpus, args.mem)
    if "job" not in job:
        return job
    tidy({job["job"]})
    return describe(job)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("ensure")
    p.add_argument("--rev", required=True)
    p.add_argument("--gpu-types", default=",".join(ALLOWED_GPU_TYPES))
    p.add_argument("--cpus", type=int, default=4)
    p.add_argument("--mem", default="16G")
    sub.add_parser("status")
    sub.add_parser("stop")
    args = parser.parse_args()

    if args.command == "ensure":
        result = ensure(args)
    else:
        live = [j for j in my_jobs() if j["state"] in LIVE_STATES]
        if args.command == "stop":
            cancel(live)
            live = []
        result = describe(live[0] if live else None)
    print(json.dumps(result))


if __name__ == "__main__":
    main()

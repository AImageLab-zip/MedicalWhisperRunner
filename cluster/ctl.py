#!/usr/bin/env python3
"""Keeps the workers' Slurm jobs. Runs on the cluster's login node as the service account, called over
SSH by the gateway, which also copies it there. Only the standard library: the node has nothing else.

    ctl.py ensure '{"<model>": <jobs wanted>}' [--connected JOB,…] [--cancel JOB,…] [--unqueue JOB,…]
    ctl.py stop         cancels every job and submits none

Settings come from cluster.json, beside this directory; jobs.json, in the base directory, remembers what
was submitted. Prints one JSON line.

Slurm not showing a job proves nothing: a controller that restarts answers with an empty list, or not at
all. A job counts as gone only when Slurm gives its final state, or no longer knows it while its worker is
away, in several answers in a row. In doubt nothing is submitted and nothing is cancelled."""
import argparse
import fcntl
import getpass
import json
import os
import re
import subprocess
import time
import uuid
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
BASE = CODE.parents[1]                      # <base>/code/<revision>/cluster/ctl.py
COMMAND_TIMEOUT = float(os.environ.get("CTL_COMMAND_TIMEOUT", 20))
UNSURE = float(os.environ.get("CTL_UNSURE", 120))
"""Seconds to look for a job whose submission got no answer; and for which a job must be missing."""
MISSING_ANSWERS = 3
FIRST_WAIT, LONGEST_WAIT = float(os.environ.get("CTL_FIRST_WAIT", 20)), 900
"""Between submissions, doubling as long as the jobs die young. It never gives up."""
BACKFILL = float(os.environ.get("CTL_BACKFILL", 60))
"""Seconds a job may be pending without that meaning that every card is taken: Slurm starts them in rounds."""
GREW_UP = float(os.environ.get("CTL_GREW_UP", 600))
FINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY", "BOOT_FAIL", "DEADLINE",
         "PREEMPTED"}


class NoAnswer(Exception):
    """Slurm did not answer: nothing can be concluded."""


class Refused(Exception):
    """Slurm said no."""


def run(*command: str, env: dict | None = None) -> str:
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=COMMAND_TIMEOUT, env=env)
    except subprocess.TimeoutExpired:
        raise NoAnswer(f"{command[0]} did not answer in {COMMAND_TIMEOUT:.0f} s") from None
    if done.returncode:
        raise Refused(done.stderr.strip()[-300:] or f"{command[0]} failed")
    return done.stdout


def queue(prefix: str) -> dict[str, dict]:
    """The account's jobs of this service that Slurm shows as alive."""
    try:
        out = run("squeue", "-h", "-u", getpass.getuser(), "-t", "PENDING,CONFIGURING,RUNNING,COMPLETING,SUSPENDED",
                  "-o", "%i|%T|%j|%N|%k|%r")
    except Refused as error:
        raise NoAnswer(f"squeue: {error}") from None
    jobs = {}
    for line in out.splitlines():
        job, state, name, node, tag, reason = line.split("|", 5)
        if name.startswith(prefix):
            jobs[job] = {"state": state, "name": name, "node": node, "tag": tag, "reason": reason}
    return jobs


def fate(job: str) -> str | None:
    """A job's final state, "UNKNOWN" if Slurm does not know it (any more), None if it is still there."""
    try:
        out = run("scontrol", "-o", "show", "job", job)
    except Refused as error:
        if "invalid job id" in str(error).lower():
            return "UNKNOWN"
        raise NoAnswer(f"scontrol: {error}") from None
    state = re.search(r"JobState=(\w+)", out)
    return state[1] if state and state[1] in FINAL else None


class Jobs:
    """What was submitted, one entry a job, and for each model when the next may be."""

    def __init__(self, config: dict) -> None:
        self.config, self.path = config, BASE / "jobs.json"
        try:
            self.data = json.loads(self.path.read_text())
        except FileNotFoundError:
            self.data = {"jobs": {}, "models": {}}

    def save(self) -> None:
        partial = self.path.with_suffix(".partial")
        partial.write_text(json.dumps(self.data, indent=1))
        partial.replace(self.path)

    def model(self, name: str) -> dict:
        return self.data["models"].setdefault(name, {"deaths": 0, "next": 0, "reason": None, "sending": None})

    def buried(self, job: str, why: str) -> None:
        entry = self.data["jobs"].pop(job)
        model, now = self.model(entry["model"]), time.time()
        if entry.get("asked") or why == "COMPLETED" or (entry.get("unqueued") and why == "CANCELLED"):        # workers end well only when they are told to
            return
        if entry["started"] and now - entry["started"] > GREW_UP:
            model["deaths"] = 0
        model["deaths"] += 1
        model.update(next=now + self.wait(model["deaths"]), reason=f"job {job} ended: {why} (see logs/{entry['mode']}-{job}.log)")

    @staticmethod
    def wait(deaths: int) -> float:
        """The first successor comes at once."""
        return 0 if deaths == 1 else min(FIRST_WAIT * 2 ** (deaths - 2), LONGEST_WAIT)

    def look(self, connected: set[str]) -> None:
        """Brings the entries up to date with Slurm."""
        now, shown = time.time(), queue(self.config["name"])
        # jobs whose submission got no answer, and any other of ours that is not on file
        for job, seen in shown.items():
            if job not in self.data["jobs"]:
                mode, _, rest = seen["tag"].partition(":")
                name, _, rev = rest.partition(":")
                if name in self.config["models"]:
                    self.data["jobs"][job] = {"model": name, "mode": mode, "rev": rev.split(":")[0], "at": now,
                                              "started": 0}
        for name in self.config["models"]:
            sending = self.model(name)["sending"]
            if sending and (any(s["tag"].endswith(sending["id"]) for s in shown.values()) or now - sending["at"] > UNSURE):
                self.model(name)["sending"] = None
        for job, entry in list(self.data["jobs"].items()):
            if job in shown:
                entry.update(state=shown[job]["state"], node=shown[job]["node"], reason=shown[job]["reason"],
                             missing=0, since=0)
                if entry["state"] == "RUNNING" and not entry["started"]:
                    entry["started"] = now
                continue
            entry["state"] = "UNSURE"
            end = fate(job)
            if end is None:
                continue
            if end != "UNKNOWN":
                self.buried(job, end)
                continue
            entry["missing"] = entry.get("missing", 0) + 1
            entry["since"] = entry.get("since") or now
            if job not in connected and entry["missing"] >= MISSING_ANSWERS and now - entry["since"] >= UNSURE:
                self.buried(job, "Slurm no longer knows it")

    def submit(self, name: str, mode: str) -> None:
        settings, tag = self.config["models"][name], uuid.uuid4().hex[:8]
        if mode == "install":
            options = ["-c", "4", "--mem=8G", "--time=60"]
        else:
            options = [f"--gres=shard:{settings['shards']}", "-c", str(settings["cpus"]), f"--mem={settings['mem']}",
                       f"--time={settings['time']}", "--signal=B:TERM@120"]
            if settings.get("constraint"):
                options.append(f"--constraint={settings['constraint']}")
        # on file before it is sent: without an answer, the job may still have been created
        self.model(name)["sending"] = {"id": tag, "at": time.time()}
        self.save()
        environment = os.environ | {"WHISPER_BASE": str(BASE), "WHISPER_CODE": str(CODE), "WHISPER_MODEL": name}
        try:
            out = run("sbatch", "--parsable", "--no-requeue", "-n", "1", "-p", self.config["partition"],
                      "-J", f"{self.config['name']}-{name}"[:60], "--comment", f"{mode}:{name}:{CODE.name}:{tag}",
                      "-o", str(BASE / "logs" / f"{mode}-%j.log"), "--chdir", str(CODE), *options,
                      str(CODE / "cluster" / "job.sh"), mode, env=environment)
        except Refused as error:
            model = self.model(name)
            model["deaths"] += 1
            model.update(sending=None, reason=f"Slurm refused the job: {error}",
                         next=time.time() + max(FIRST_WAIT, self.wait(model["deaths"])))
            return
        self.model(name)["sending"] = None
        self.data["jobs"][out.strip().split(";")[0]] = {
            "model": name, "mode": mode, "rev": CODE.name, "at": time.time(), "started": 0, "state": "PENDING"}

    def cancel(self, chosen: list[str]) -> None:
        chosen = [j for j in chosen if j in self.data["jobs"]]
        for job in chosen:
            try:
                run("scancel", job)
            except Refused:
                pass        # it has just ended: look() will tell
            self.data["jobs"][job]["asked"] = True

    def unqueue(self, chosen: list[str]) -> None:
        """Cancels jobs only if they have not started in the meantime."""
        for job in chosen:
            if job in self.data["jobs"]:
                try:
                    run("scancel", "--state=PENDING", job)
                except Refused:
                    pass
                self.data["jobs"][job]["unqueued"] = True


def ensure(jobs: Jobs, wanted: dict[str, int], connected: set[str], cancel: list[str], unqueue: list[str]) -> dict:
    jobs.look(connected)
    jobs.cancel(cancel)
    jobs.unqueue(unqueue)
    report, now = {}, time.time()
    for name in jobs.config["models"]:
        model, want = jobs.model(name), wanted.get(name, 0)
        mine = {j: e for j, e in jobs.data["jobs"].items() if e["model"] == name}
        workers = {j: e for j, e in mine.items()
                   if e["mode"] == "worker" and e["rev"] == CODE.name and not e.get("asked")}
        installed = (CODE / f"installed-{name}").exists()
        state = "OK"
        if want > len(workers):
            if model["sending"]:
                state = "UNSURE"
            elif not installed and any(e["mode"] == "install" for e in mine.values()):
                state = "INSTALLING"
            elif now < model["next"]:
                state = "WAITING"
            elif any(e["state"] == "PENDING" for e in workers.values()):
                state = "FULL"      # no card is free: another job would only wait beside it
            else:
                jobs.submit(name, "worker" if installed else "install")
                state = "REFUSED" if jobs.model(name)["next"] > now else "SUBMITTED" if installed else "INSTALLING"
        elif any(e["state"] == "PENDING" for e in workers.values()):
            state = "FULL"
        if state == "FULL" and not any(e["state"] == "PENDING" and now - e["at"] > BACKFILL for e in workers.values()):
            state = "STARTING"
        if any(e["state"] == "UNSURE" for e in workers.values()):
            state = "UNSURE"
        report[name] = {"state": state, "reason": model["reason"] if state in ("WAITING", "REFUSED") else None,
                        "next_try_s": max(0, round(model["next"] - now)) if state in ("WAITING", "REFUSED") else 0,
                        "jobs": {j: {k: e.get(k) for k in ("state", "node", "rev", "mode", "reason", "started", "asked")}
                                 for j, e in jobs.data["jobs"].items() if e["model"] == name}}
    return {"models": report}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("ensure")
    command.add_argument("wanted", type=json.loads)
    for option in ("--connected", "--cancel", "--unqueue"):
        command.add_argument(option, default="", type=str)
    commands.add_parser("stop")
    args = parser.parse_args()
    config = json.loads((CODE / "cluster.json").read_text())
    (BASE / "logs").mkdir(exist_ok=True)
    for log in (BASE / "logs").glob("*.log"):
        if time.time() - log.stat().st_mtime > 14 * 86400:
            log.unlink(missing_ok=True)
    with open(BASE / "ctl.lock", "w") as lock:      # one check at a time
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print(json.dumps({"error": "another check is under way"}))
            return
        jobs = Jobs(config)
        try:
            if args.command == "stop":
                jobs.look(set())
                jobs.cancel(list(jobs.data["jobs"]))
                result = {"cancelled": list(jobs.data["jobs"])}
            else:
                split = [[j for j in text.split(",") if j] for text in (args.connected, args.cancel, args.unqueue)]
                result = ensure(jobs, args.wanted, set(split[0]), *split[1:])
        except NoAnswer as error:
            result = {"error": str(error)}
        jobs.save()
    print(json.dumps(result))


if __name__ == "__main__":
    main()

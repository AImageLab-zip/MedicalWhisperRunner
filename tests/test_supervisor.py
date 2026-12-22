"""How many jobs each model gets when several share the cards: a second model stands beside the real one."""
import dataclasses
import time

import numpy as np
import pytest

import test_api  # noqa: F401  (its environment)
from gateway import config
from gateway.cluster import MAX_WORKERS, Supervisor
from gateway.dispatch import Clip, Dispatcher

FIRST = config.MODELS[config.DEFAULT_MODEL]
SECOND = dataclasses.replace(FIRST, id="second", aliases=(), min_workers=0)


class Socket:
    async def send_text(self, text):
        self.told = text

    async def send_bytes(self, data):
        pass


def clip(live: bool = False, seconds: float = 20) -> Clip:
    return Clip(np.zeros(int(seconds * 16000), np.int16), None, False, live, "c", test_api.asyncio.Future())


@pytest.fixture
def two():
    pools = {m.id: Dispatcher(m) for m in (FIRST, SECOND)}
    return Supervisor(pools), *pools.values()


def run(coroutine):
    return test_api.asyncio.run(coroutine)


def join(supervisor, pool, job):
    worker = pool.join(Socket(), {"job": job, "rev": supervisor.rev})
    worker.stopping = False
    return worker


def test_on_demand_model(two):
    async def go():
        supervisor, first, second = two
        assert supervisor.wanted() == {FIRST.id: 1, "second": 0}
        second.put(clip())
        assert supervisor.wanted() == {FIRST.id: 1, "second": 1}
        second.files.clear()
        second.last_request = time.monotonic() - 9
        assert supervisor.wanted()["second"] == 1       # stays a while
        second.last_request = float("-inf")
        assert supervisor.wanted()["second"] == 0
    run(go())


def test_total_and_precedence(two):
    async def go():
        supervisor, first, second = two
        join(supervisor, first, "1").stopping = False
        join(supervisor, second, "2")
        for pool in (first, second):
            for worker in pool.workers:
                worker.batch = [clip()]
            for _ in range(400):
                pool.put(clip())
        for _ in range(20):
            want = supervisor.wanted()
            for name, pool in supervisor.pools.items():
                await supervisor.let_go(name, pool, want[name])
                pool.workers = [w for w in pool.workers if not w.stopping]
                while len(pool.workers) < want[name]:
                    join(supervisor, pool, f"{name}{len(pool.workers)}").batch = [clip()]
        assert sum(want.values()) == MAX_WORKERS
        assert want[FIRST.id] == MAX_WORKERS - 1 and want["second"] == 1
    run(go())


def test_restart_counts_what_runs(two):
    async def go():
        supervisor, first, _ = two
        for job in "123":
            join(supervisor, first, job)
        assert supervisor.wanted()[FIRST.id] == 3
    run(go())


def test_last_worker_stays(two):
    async def go():
        supervisor, first, _ = two
        for job in "12":
            join(supervisor, first, job).idle_since = time.monotonic() - 1e4
        await supervisor.let_go(FIRST.id, first, 1)
        await supervisor.let_go(FIRST.id, first, 1)
        assert sum(w.stopping for w in first.workers) == 1
    run(go())


def test_queued_job_is_not_lost(two):
    """A job that waits for Slurm to start it is never cancelled while its model needs it."""
    async def go():
        supervisor, first, _ = two
        jobs = {"7": {"mode": "worker", "state": "PENDING", "rev": supervisor.rev}}
        assert supervisor.to_cancel(FIRST.id, first, jobs) == ([], [])
        jobs["7"]["state"] = "RUNNING"
        assert supervisor.to_cancel(FIRST.id, first, jobs) == ([], [])
        supervisor.seen["7"] -= 1e4
        assert supervisor.to_cancel(FIRST.id, first, jobs) == (["7"], [])
    run(go())

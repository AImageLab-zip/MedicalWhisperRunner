"""Lets a worker on the cluster reach a gateway that listens only on this machine, for trials. Everything goes
through the standard input and output of ssh and of a step of the worker's own job, and no port is opened
to the network. The worker calls ws://127.0.0.1:18080/internal/worker.

    python tests/relay.py <gateway port> ssh <account@login> srun --overlap -u --jobid=<job> python3 <this file> node"""
import asyncio
import sys


async def pipe(reader, writer) -> None:
    try:
        while data := await reader.read(1 << 16):
            writer.write(data)
            await writer.drain()
    except OSError:
        pass
    finally:
        writer.close()


async def node() -> None:
    """One connection of the worker, then ends."""
    loop, done = asyncio.get_running_loop(), asyncio.Event()
    stdin = asyncio.StreamReader()
    await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(stdin), sys.stdin)
    transport, protocol = await loop.connect_write_pipe(
        lambda: asyncio.streams.FlowControlMixin(loop=loop), sys.stdout)
    stdout = asyncio.StreamWriter(transport, protocol, None, loop)

    async def worker(reader, writer) -> None:
        server.close()
        await asyncio.wait([asyncio.create_task(pipe(reader, stdout)), asyncio.create_task(pipe(stdin, writer))],
                           return_when=asyncio.FIRST_COMPLETED)
        done.set()
    server = await asyncio.start_server(worker, "127.0.0.1", 18080)
    await done.wait()


async def here(port: int, command: list[str]) -> None:
    while True:
        far = await asyncio.create_subprocess_exec(*command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
        if first := await far.stdout.read(1 << 16):         # the worker has called
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(first)
            await asyncio.wait([asyncio.create_task(pipe(far.stdout, writer)), asyncio.create_task(pipe(reader, far.stdin))],
                               return_when=asyncio.FIRST_COMPLETED)
        if far.returncode is None:
            far.terminate()
        await far.wait()
        print("the connection ended, again in 2 s", flush=True)
        await asyncio.sleep(2)


asyncio.run(node() if sys.argv[1] == "node" else here(int(sys.argv[1]), sys.argv[2:]))

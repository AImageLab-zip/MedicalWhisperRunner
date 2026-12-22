"""Lets a worker on the cluster reach a gateway that only listens on this machine's loopback, for trials.

    in the job:   bridge.py node <secret file>       prints its port; the worker calls ws://127.0.0.1:18080
    here:         bridge.py here <port> <secret file> <gateway port>     behind ssh -L <port>:<node>:<port>

"here" keeps a spare connection open; "node" joins it to the worker's next one."""
import asyncio
import sys
from pathlib import Path


async def pipe(reader, writer):
    try:
        while data := await reader.read(1 << 16):
            writer.write(data)
            await writer.drain()
    except OSError:
        pass
    finally:
        writer.close()


async def node(secret: bytes):
    spare: asyncio.Queue = asyncio.Queue()

    async def from_here(reader, writer):
        if (await reader.readline()).strip() == secret:
            await spare.put((reader, writer))
        else:
            writer.close()

    async def from_worker(reader, writer):
        other_reader, other_writer = await spare.get()
        other_writer.write(b"go\n")
        await asyncio.gather(pipe(reader, other_writer), pipe(other_reader, writer))

    outside = await asyncio.start_server(from_here, "0.0.0.0", 0)
    await asyncio.start_server(from_worker, "127.0.0.1", 18080)
    print("bridge port", outside.sockets[0].getsockname()[1], flush=True)
    await asyncio.Event().wait()


async def here(port: int, secret: bytes, gateway: int):
    running = set()
    while True:
        try:
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(secret + b"\n")
            if not await reader.readline():
                raise OSError
            local_reader, local_writer = await asyncio.open_connection("127.0.0.1", gateway)
            for one in (pipe(reader, local_writer), pipe(local_reader, writer)):
                task = asyncio.create_task(one)
                running.add(task)
                task.add_done_callback(running.discard)
        except OSError:
            await asyncio.sleep(1)


if __name__ == "__main__":
    if sys.argv[1] == "node":
        asyncio.run(node(Path(sys.argv[2]).read_bytes().strip()))
    else:
        asyncio.run(here(int(sys.argv[2]), Path(sys.argv[3]).read_bytes().strip(), int(sys.argv[4])))

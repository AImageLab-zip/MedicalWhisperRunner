"""For whoever runs the service, inside the gateway's container:

    python -m gateway.control status      workers, cards, queues, and why something is not running
    python -m gateway.control pause       ends every job and starts none, until
    python -m gateway.control resume"""
import json
import sys
import time
import urllib.request

from . import config


def status() -> dict:
    request = urllib.request.Request("http://127.0.0.1:8080/internal/status",
                                     headers={"Authorization": f"Bearer {config.WORKER_TOKEN}"})
    with urllib.request.urlopen(request, timeout=10) as answer:
        return json.load(answer)


def main() -> None:
    match sys.argv[1:]:
        case ["status"]:
            print(json.dumps(status(), indent=2))
        case ["pause"]:
            config.PAUSED.touch()
            print("Pausing: the workers end after the batch they have.")
            for _ in range(60):
                time.sleep(2)
                now = status()
                left = [job for m in now["models"].values() for job in m["jobs"]]
                if now["paused"] and not left and not any(m["workers"] for m in now["models"].values()):
                    print("No job is left.")
                    return
            sys.exit(f"Some jobs are still there: {left}. See: python -m gateway.control status")
        case ["resume"]:
            config.PAUSED.unlink(missing_ok=True)
            print("Resumed: the first worker takes about a minute.")
        case _:
            sys.exit(__doc__)


if __name__ == "__main__":
    main()

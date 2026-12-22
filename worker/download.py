"""The model's files at the pinned revision, checked against the hashes the Hub lists.

    python -m worker.download <weights directory>
"""
import hashlib
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from .engine import FILES, REPO, REVISION


def main() -> None:
    where = Path(sys.argv[1])
    listed = {f.rfilename: f for f in HfApi().model_info(REPO, revision=REVISION, files_metadata=True).siblings}
    for name in FILES:
        path = Path(hf_hub_download(REPO, name, revision=REVISION, local_dir=where))
        entry = listed[name]
        if entry.lfs:
            with open(path, "rb") as file:
                good = hashlib.file_digest(file, "sha256").hexdigest() == entry.lfs.sha256
        else:
            data = path.read_bytes()
            good = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == entry.blob_id
        if not good:
            sys.exit(f"{name}: wrong hash")
        print(f"{name}: OK", flush=True)
    (where / "complete").write_text(REVISION + "\n")


if __name__ == "__main__":
    main()

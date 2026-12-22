#!/bin/bash
# What runs on the compute nodes. Submitted by cluster/ctl.py from the login node:
#
#   job.sh install           the Python environment and the model (CPU only, first start or update)
#   job.sh worker            one GPU worker
#   job.sh python <args>     anything else in the same environment (measurements)
#
# Everything lives under WHISPER_BASE, on the shared disk: the account's home is small. The Python
# environment is one archive there, unpacked on the node's own disk by the first job that needs it: tens of
# thousands of small files are slow to start from, and a burden for a shared file system.
set -euo pipefail
umask 077
BASE=${WHISPER_BASE:?}
: "${WHISPER_MODEL:=cohere-transcribe-2.0}"
CODE=${WHISPER_CODE:?}
cd "$CODE"
WEIGHTS=$BASE/weights/$WHISPER_MODEL
LOCAL=/tmp/whisper-$(id -u)
mkdir -p "$LOCAL/home"
export HOME=$LOCAL/home UV_CACHE_DIR=$LOCAL/uv-cache UV_NO_PROGRESS=1
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}
# One environment for each set of the worker's own dependencies: the gateway's do not matter here.
LOCK=$("$BASE/bin/uv" export --quiet --frozen --only-group worker | grep -v '^#' | sha256sum | cut -c1-12)
ENVIRONMENT=$LOCAL/env-$LOCK        # the same path on every node: environments cannot be moved
ARCHIVE=$BASE/env-$LOCK.tar

# Unpacks the environment unless this node has it; two jobs starting together do it once.
unpack() {
    exec 9>"$LOCAL/lock"
    flock 9
    if [ ! -f "$ENVIRONMENT/complete" ]; then
        local started=$SECONDS
        rm -rf "$ENVIRONMENT"
        tar -xf "$ARCHIVE" -C "$LOCAL"
        touch "$ENVIRONMENT/complete"
        echo "environment unpacked in $((SECONDS - started)) s"
    fi
    exec 9>&-
}

mode=$1
shift
case $mode in
    install)
        if [ ! -f "$ARCHIVE" ]; then
            rm -rf "$ENVIRONMENT"
            export UV_PYTHON_INSTALL_DIR=$ENVIRONMENT/python UV_PYTHON_PREFERENCE=only-managed
            export UV_PROJECT_ENVIRONMENT=$ENVIRONMENT/venv
            "$BASE/bin/uv" sync --locked --only-group worker --python 3.12 --compile-bytecode
            tar -cf "$ARCHIVE.partial" -C "$LOCAL" "env-$LOCK"
            mv "$ARCHIVE.partial" "$ARCHIVE"
            touch "$ENVIRONMENT/complete"
            rm -rf "$UV_CACHE_DIR"
        fi
        unpack
        if [ ! -f "$WEIGHTS/complete" ]; then
            # Not every node has certificate authorities, and the xet downloader reads only the system's.
            SSL_CERT_FILE=$("$ENVIRONMENT/venv/bin/python" -m certifi)
            export SSL_CERT_FILE HF_HUB_DISABLE_XET=1 HF_HOME=$LOCAL/hf
            "$ENVIRONMENT/venv/bin/python" -m worker.download "$WEIGHTS"
        fi
        touch "$CODE/installed-$WHISPER_MODEL"
        echo "installed"
        ;;
    worker)
        unpack
        SSL_CERT_FILE=$("$ENVIRONMENT/venv/bin/python" -m certifi)
        export SSL_CERT_FILE
        set -a
        . ./worker.env
        set +a
        WHISPER_SHARDS=$("$ENVIRONMENT/venv/bin/python" -c 'import json, sys
print(json.load(open("cluster.json"))["models"][sys.argv[1]]["shards"])' "$WHISPER_MODEL")
        export HF_HUB_OFFLINE=1 WHISPER_REV=${CODE##*/} WHISPER_SHARDS WHISPER_MODEL
        exec "$ENVIRONMENT/venv/bin/python" -m worker.main --weights "$WEIGHTS"
        ;;
    python)
        unpack
        export HF_HUB_OFFLINE=1 WHISPER_WEIGHTS=$WEIGHTS
        exec "$ENVIRONMENT/venv/bin/python" "$@"
        ;;
    *) echo "job.sh: unknown mode $mode" >&2; exit 2 ;;
esac

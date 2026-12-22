#!/bin/bash
# What runs on the compute nodes. Submitted by cluster/ctl.py from the login node:
#
#   job.sh install           the Python environment and the model (CPU only, first start or update)
#   job.sh worker            one GPU worker
#   job.sh python <args>     anything else in the same environment (measurements)
#
# The nodes have no curl, git or CA bundle, and the account's home is small: everything lives under
# WHISPER_BASE (on /work).
set -euo pipefail
umask 077
BASE=${WHISPER_BASE:?}
CODE=${WHISPER_CODE:?}
cd "$CODE"
# One environment for each set of the worker's own dependencies: the gateway's do not matter here.
LOCK=$(HOME=$BASE/home UV_CACHE_DIR=$BASE/uv-cache "$BASE/bin/uv" export --quiet --frozen --only-group worker | grep -v '^#' | sha256sum | cut -c1-12)
ENVIRONMENT=$BASE/env-$LOCK
WEIGHTS=$BASE/weights/cohere-transcribe-2.0
export HOME=$BASE/home UV_CACHE_DIR=$BASE/uv-cache UV_PYTHON_INSTALL_DIR=$BASE/python
export UV_PYTHON_PREFERENCE=only-managed UV_PROJECT_ENVIRONMENT=$ENVIRONMENT UV_NO_PROGRESS=1
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}
mkdir -p "$HOME"
if [ -x "$ENVIRONMENT/bin/python" ]; then
    SSL_CERT_FILE=$("$ENVIRONMENT/bin/python" -m certifi 2>/dev/null) && export SSL_CERT_FILE
fi

mode=$1
shift
case $mode in
    install)
        "$BASE/bin/uv" sync --locked --only-group worker --python 3.12 --compile-bytecode
        SSL_CERT_FILE=$("$ENVIRONMENT/bin/python" -m certifi)
        export SSL_CERT_FILE HF_HOME=$BASE/hf-cache
        # The xet downloader reads only the system's certificates, which the nodes lack.
        export HF_HUB_DISABLE_XET=1
        [ -f "$WEIGHTS/complete" ] || "$ENVIRONMENT/bin/python" -m worker.download "$WEIGHTS"
        touch "$CODE/installed"
        echo "installed"
        ;;
    worker)
        set -a
        . ./worker.env
        set +a
        export HF_HUB_OFFLINE=1 WHISPER_REV=${CODE##*/}
        exec "$ENVIRONMENT/bin/python" -m worker.main --weights "$WEIGHTS"
        ;;
    python)
        export HF_HUB_OFFLINE=1 WHISPER_WEIGHTS=$WEIGHTS
        exec "$ENVIRONMENT/bin/python" "$@"
        ;;
    *) echo "job.sh: unknown mode $mode" >&2; exit 2 ;;
esac

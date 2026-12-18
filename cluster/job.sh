#!/bin/bash
# Slurm batch script for the transcription backend. Submitted by
# cluster/whisperctl.py, which sets the job name, the GPU type and --chdir (the
# directory gateway.py copies the code to). Not meant to be run by hand.
#
# The compute nodes have no curl, git or CA bundle: everything comes from that
# directory (bin/uv included) or is fetched by uv and huggingface_hub, which
# carry their own certificates.
set -euo pipefail

RUN=run
mkdir -p "$RUN"
phase() { echo "$1" > "$RUN/phase-$SLURM_JOB_ID"; echo "==> $1"; }

set -a; [[ -f .env ]] && source .env; set +a

export UV_PYTHON_INSTALL_DIR="$PWD/.uv-python"
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
UV="$PWD/bin/uv"

phase "installing the Python environment"
"$UV" sync --locked --no-dev --extra gpu --python 3.12

MODEL="${WHISPER_MODEL:-models/medical-whisper-large-v3-ct2}"
if [[ "$MODEL" == models/medical-whisper-large-v3-ct2 && ! -f "$MODEL/model.bin" ]]; then
  phase "downloading and converting the model (first start only, several minutes)"
  # Throwaway environment and cache on the node's local disk: torch is several GB
  # and is needed only for this conversion.
  TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
  HF_DIR="$TMP/hf"
  UV_PROJECT_ENVIRONMENT="$TMP/venv" UV_CACHE_DIR="$TMP/uv-cache" \
    "$UV" sync --locked --no-dev --extra convert --python 3.12
  export HF_HOME="$TMP/hf-home"
  # No system CA bundle here: use certifi's, and plain HTTPS downloads (the xet
  # downloader only reads the system store).
  export SSL_CERT_FILE=$("$TMP/venv/bin/python" -c 'import certifi; print(certifi.where())')
  export HF_HUB_DISABLE_XET=1
  "$TMP/venv/bin/python" - "$HF_DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download
from transformers import WhisperTokenizerFast
snapshot_download("Na0s/Medical-Whisper-Large-v3", local_dir=sys.argv[1])
# that repo ships slow-tokenizer files only; faster-whisper needs tokenizer.json
WhisperTokenizerFast.from_pretrained(sys.argv[1]).save_pretrained(sys.argv[1])
PY
  mkdir -p models
  "$TMP/venv/bin/ct2-transformers-converter" --model "$HF_DIR" \
    --output_dir "$MODEL.partial" --copy_files tokenizer.json preprocessor_config.json \
    --quantization float16 --force
  mv "$MODEL.partial" "$MODEL"
  rm -rf "$TMP"; trap - EXIT
fi

# CTranslate2 needs cuBLAS and cuDNN; the node image has only the driver.
NVIDIA_LIBS="$UV_PROJECT_ENVIRONMENT/lib/python3.12/site-packages/nvidia"
export LD_LIBRARY_PATH="$NVIDIA_LIBS/cublas/lib:$NVIDIA_LIBS/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Slurm hands this job exactly one GPU, visible as device 0.
export WHISPER_DEVICE=cuda WHISPER_DEVICE_INDEX=0 WHISPER_STATUS_PORT=0
export WHISPER_COMPUTE="${WHISPER_COMPUTE:-auto}"
# Checked by server.py against the real card before the model is loaded.
export WHISPER_ALLOWED_GPUS="GTX 1080 Ti,RTX 2080 Ti"

# All jobs on a node share its network namespace: take whatever port is free.
PORT=$("$UV_PROJECT_ENVIRONMENT/bin/python" -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1])')
HOST=$(hostname -I | awk '{print $1}')
echo "{\"host\": \"$HOST\", \"port\": $PORT}" > "$RUN/endpoint-$SLURM_JOB_ID.tmp"
mv "$RUN/endpoint-$SLURM_JOB_ID.tmp" "$RUN/endpoint-$SLURM_JOB_ID"

phase "loading the model"
# No access log: the request line of /ws carries the token.
exec "$UV_PROJECT_ENVIRONMENT/bin/uvicorn" server:app --host 0.0.0.0 --port "$PORT" --no-access-log

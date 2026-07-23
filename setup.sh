#!/usr/bin/env bash
# One-shot setup for MedicalWhisperRunner: installs uv if needed, syncs the
# Python environment, creates .env, generates the TLS cert, and (optionally)
# downloads/converts the medical Whisper model.
#
# Usage:
#   ./setup.sh                 # deps + .env + certs (no model download)
#   ./setup.sh --with-model     # also download + convert the medical model
#   ./setup.sh --ip 1.2.3.4     # pin the IP baked into the TLS cert's SAN
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

WITH_MODEL=0
CERT_IP=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-model) WITH_MODEL=1; shift ;;
    --ip) CERT_IP="$2"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

log() { printf '\n==> %s\n' "$1"; }

# --- 1. uv -------------------------------------------------------------
if ! command -v uv >/dev/null 2>&1; then
  log "Installing uv (Python package/venv manager)..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
log "uv $(uv --version)"

# --- 2. Python environment ----------------------------------------------
if [[ $WITH_MODEL -eq 1 ]]; then
  log "Syncing Python environment (including model-conversion deps)..."
  uv sync --extra convert
else
  log "Syncing Python environment..."
  uv sync
fi

# --- 3. .env -------------------------------------------------------------
if [[ ! -f .env ]]; then
  log "Creating .env from .env.example..."
  cp .env.example .env
  TOKEN=$(uv run python -c "import secrets; print(secrets.token_urlsafe(32))")
  sed -i "s/^WHISPER_API_TOKEN=.*/WHISPER_API_TOKEN=$TOKEN/" .env
  echo "Generated WHISPER_API_TOKEN and wrote it to .env."
else
  log ".env already exists, leaving it untouched."
fi

# --- 4. TLS cert -----------------------------------------------------------
if [[ -z "$CERT_IP" ]]; then
  CERT_IP=$(ip -4 route get 1 2>/dev/null | awk '{for(i=1;i<=NF;i++) if ($i=="src") print $(i+1)}')
fi
if [[ -z "$CERT_IP" ]]; then
  echo "Could not auto-detect a LAN IP; pass one explicitly with --ip <ip>." >&2
  exit 1
fi

regenerate_cert=1
if [[ -f certs/cert.pem && -f certs/key.pem ]]; then
  # Regenerate if the cert's IP SAN doesn't match the current host IP (e.g. the box
  # got a new address since the cert was issued) — a stale IP there is a real bug,
  # not just the expected self-signed-root browser warning.
  cert_san=$(openssl x509 -in certs/cert.pem -noout -ext subjectAltName 2>/dev/null || true)
  if [[ "$cert_san" == *"IP Address:$CERT_IP"* ]]; then
    regenerate_cert=0
    log "certs/cert.pem already covers IP:$CERT_IP, leaving it untouched."
  else
    log "certs/cert.pem's SAN doesn't cover the current IP ($CERT_IP) — regenerating..."
  fi
fi

if [[ $regenerate_cert -eq 1 ]]; then
  log "Generating self-signed TLS cert for IP:$CERT_IP..."
  mkdir -p certs
  # Written to temp files then moved into place rather than overwritten directly:
  # certs/ here can be root-owned from a prior manual setup, and a rename only needs
  # write permission on the directory, not on the file being replaced.
  tmp_key=$(mktemp certs/.key.pem.XXXXXX)
  tmp_cert=$(mktemp certs/.cert.pem.XXXXXX)
  openssl req -x509 -newkey rsa:2048 -nodes -keyout "$tmp_key" -out "$tmp_cert" -days 365 \
    -subj "/CN=whisper-live" \
    -addext "subjectAltName=IP:$CERT_IP,IP:127.0.0.1,DNS:localhost"
  chmod 640 "$tmp_key"
  chmod 644 "$tmp_cert"
  mv "$tmp_key" certs/key.pem
  mv "$tmp_cert" certs/cert.pem
  echo "Cert covers IP:$CERT_IP, IP:127.0.0.1, DNS:localhost."
  echo "Restart any running server.py/webserver.py to pick up the new cert."
fi

# --- 5. Model --------------------------------------------------------------
CT2_DIR="models/medical-whisper-large-v3-ct2"
if [[ -f "$CT2_DIR/model.bin" ]]; then
  log "Medical model already converted at $CT2_DIR."
elif [[ $WITH_MODEL -eq 1 ]]; then
  log "Downloading Na0s/Medical-Whisper-Large-v3..."
  HF_DIR="models/medical-whisper-large-v3-hf"
  uv run python -c "
from huggingface_hub import snapshot_download
snapshot_download('Na0s/Medical-Whisper-Large-v3', local_dir='$HF_DIR')
"
  log "Materializing the fast tokenizer (that repo only ships the slow one)..."
  uv run python -c "
from transformers import WhisperTokenizerFast
tok = WhisperTokenizerFast.from_pretrained('$HF_DIR')
tok.save_pretrained('$HF_DIR')
"
  log "Converting to CTranslate2 format..."
  uv run ct2-transformers-converter \
    --model "$HF_DIR" \
    --output_dir "$CT2_DIR" \
    --copy_files tokenizer.json preprocessor_config.json \
    --quantization float16 --force
  echo "Model ready at $CT2_DIR."
else
  log "Skipping model download (pass --with-model to fetch + convert it)."
  echo "Without it, set WHISPER_MODEL=large-v3 (or another stock size) in .env" \
       "to fall back to a stock Whisper model downloaded automatically on first run."
fi

log "Setup complete."
cat <<'EOF'

Next steps:
  # transcription API (port from .env's API_PORT, default 8000)
  uv run uvicorn server:app --host 0.0.0.0 --port 8000 \
    --ssl-keyfile certs/key.pem --ssl-certfile certs/cert.pem

  # webpage (port from .env's WEB_PORT, default 8080)
  uv run uvicorn webserver:app --host 0.0.0.0 --port 8080 \
    --ssl-keyfile certs/key.pem --ssl-certfile certs/cert.pem

Or with Docker: sudo docker compose --profile api --profile web up -d
EOF

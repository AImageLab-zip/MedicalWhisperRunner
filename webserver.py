import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

# Picks up .env in the working directory (WHISPER_API_TOKEN) — same convention as
# server.py, so this page and the API it talks to read the token from the same place.
load_dotenv()

STATIC_DIR = Path(__file__).parent / "static"
API_TOKEN = os.environ.get("WHISPER_API_TOKEN", "")

app = FastAPI()


@app.get("/", response_class=HTMLResponse)
async def index():
    html = (STATIC_DIR / "index.html").read_text()
    # Substituted into a JS string literal in the page's <script> — escaped in case
    # someone hand-sets WHISPER_API_TOKEN to a value containing a quote/backslash
    # (secrets.token_urlsafe() output never does, but .env is user-editable).
    escaped_token = API_TOKEN.replace("\\", "\\\\").replace('"', '\\"')
    return html.replace("__WHISPER_API_TOKEN__", escaped_token)


# Serves everything else under static/ (there's currently nothing besides
# index.html, handled above, but this covers any assets added later).
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")

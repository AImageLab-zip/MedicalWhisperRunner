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
# Port the page opens /ws on. Empty means "the address the page itself came
# from", for when page and API share one hostname behind a reverse proxy.
API_PORT = os.environ.get("API_PORT", "8000")


def render_index(api_port: str = API_PORT) -> str:
    html = (STATIC_DIR / "index.html").read_text()
    # Substituted into a JS string literal in the page's <script> — escaped in case
    # someone hand-sets WHISPER_API_TOKEN to a value containing a quote/backslash
    # (secrets.token_urlsafe() output never does, but .env is user-editable).
    escaped_token = API_TOKEN.replace("\\", "\\\\").replace('"', '\\"')
    port = api_port if api_port.isdigit() else ""
    return html.replace("__WHISPER_API_TOKEN__", escaped_token).replace("__WHISPER_API_PORT__", port)


app = FastAPI()


@app.get("/", response_class=HTMLResponse)
async def index():
    return render_index()


# Serves everything else under static/ (there's currently nothing besides
# index.html, handled above, but this covers any assets added later).
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")

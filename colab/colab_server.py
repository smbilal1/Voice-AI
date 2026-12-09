"""The dubbing studio as one web server, for Google Colab.

At home the page runs on vite (port 3100) and the dubbing API on 9001. On Colab there is one
link (a Cloudflare tunnel), so this serves both from one port: the API routes (/dub/...) plus
the built page (frontend/dist, made with `npm run build`), plus Voice Studio (/voice/...).

    python -X utf8 -m uvicorn colab.colab_server:app --port 9001     (run from the project folder)
"""
import sys
from pathlib import Path

from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dubbing.api import app  # noqa: E402  (needs ROOT on the path first)
from voice_studio.api import app as voice_app  # noqa: E402

# Voice Studio (/voice/...), which runs on its own port at home; its startup (worker) comes along.
app.include_router(voice_app.router)

# Last, so the API routes above win; html=True serves index.html for "/".
app.mount("/", StaticFiles(directory=ROOT / "frontend" / "dist", html=True), name="page")

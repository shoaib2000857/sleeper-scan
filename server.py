"""Results console.   uvicorn server:app --port 8004   ->  http://localhost:8004

Serves the React console from web/dist when it has been built (cd web && npm ci && npm run build),
otherwise the single-file fallback page in ui/index.html."""
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="Sleeper-Scan")
ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
UI = ROOT / "ui" / "index.html"          # single-file fallback UI
DIST = ROOT / "web" / "dist"             # React console


@app.get("/api/results")
def list_results():
    return sorted(p.stem for p in RESULTS.glob("*.json")) if RESULTS.exists() else []


@app.get("/api/results/{name}")
def result(name: str):
    p = RESULTS / f"{name}.json"
    if not p.exists() or p.parent != RESULTS:
        raise HTTPException(404)
    return json.loads(p.read_text())


# ------------------------------------------------------------------ console
if (DIST / "index.html").exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            raise HTTPException(404)
        f = (DIST / path).resolve()
        if path and f.is_file() and DIST.resolve() in f.parents:
            return FileResponse(f)
        return FileResponse(DIST / "index.html")
else:
    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(UI)

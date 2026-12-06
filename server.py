"""Results dashboard.   uvicorn server:app --port 8004   ->  http://localhost:8004"""
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

app = FastAPI(title="Sleeper-Scan")
ROOT = Path(__file__).parent
RESULTS = ROOT / "results"


@app.get("/")
def index():
    return FileResponse(ROOT / "ui" / "index.html")


@app.get("/api/results")
def list_results():
    return sorted(p.stem for p in RESULTS.glob("*.json")) if RESULTS.exists() else []


@app.get("/api/results/{name}")
def result(name: str):
    p = RESULTS / f"{name}.json"
    if not p.exists() or p.parent != RESULTS:
        raise HTTPException(404)
    return json.loads(p.read_text())

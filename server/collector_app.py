"""Standalone data-collection server. Does not import or start the game pipeline."""
from __future__ import annotations

import csv
import os
import re
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
COLLECTOR_HTML = ROOT / "public" / "collector.html"
DATA_DIR = Path(os.environ.get("COLLECTOR_DATA_DIR", str(ROOT / "train" / "data")))
LOCK = threading.Lock()
LABELS = {"fist", "open", "point", "two", "pinch", "thumb", "horns", "shaka", "none"}

app = FastAPI(title="Elemental Wizard Data Collector", docs_url="/api/docs")


class Sample(BaseModel):
    label: str
    subject: str
    segment: str
    points: list[list[float]] = Field(min_length=21, max_length=21)


class Batch(BaseModel):
    samples: list[Sample] = Field(min_length=1, max_length=100)


@app.get("/", include_in_schema=False)
@app.get("/collector.html", include_in_schema=False)
def collector_page():
    if not COLLECTOR_HTML.exists():
        raise HTTPException(500, "Collector page is missing.")
    return FileResponse(COLLECTOR_HTML)


@app.get("/api/collector/health")
def health():
    return {"status": "ok", "mode": "collector-only", "labels": sorted(LABELS)}


@app.post("/api/collector/samples")
def save_samples(batch: Batch):
    validated = []
    for sample in batch.samples:
        subject = sample.subject.strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{2,32}", subject):
            raise HTTPException(400, "Participant ID must be 2-32 letters, numbers, _ or -.")
        if sample.label not in LABELS:
            raise HTTPException(400, f"Unknown gesture label: {sample.label}")
        flat = []
        for point in sample.points:
            if len(point) != 2:
                raise HTTPException(400, "Each landmark must contain x and y.")
            x, y = point
            if not (-10000 <= x <= 10000 and -10000 <= y <= 10000):
                raise HTTPException(400, "Landmark coordinate is outside the accepted range.")
            flat.extend((round(float(x), 3), round(float(y), 3)))
        validated.append((sample.label, subject, sample.segment[:100], flat))

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    saved = 0
    with LOCK:
        for label, subject, segment, flat in validated:
            path = DATA_DIR / f"collector_{subject}.csv"
            new_file = not path.exists()
            with path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                if new_file:
                    writer.writerow(["label", "subject", "segment"] + [f"{axis}{i}" for i in range(21) for axis in "xy"])
                writer.writerow([label, subject, segment] + flat)
                saved += 1
    return {"saved": saved}

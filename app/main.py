import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import predict
from .data import LABELS

BASE = os.path.dirname(os.path.abspath(__file__))
COMMIT = (os.environ.get("RENDER_GIT_COMMIT") or "dev")[:7]
MAX_CHARS = 2000

app = FastAPI(title="TicketSort", docs_url=None, redoc_url=None)

EXAMPLES = [
    "Hi, I was charged twice for my Pro plan this month. Please refund one payment.",
    "The app crashes whenever I open the reports page since the update.",
    "I never received the password reset email and now my account is locked.",
    "It would be great to have a dark mode and keyboard shortcuts.",
    "Do you offer a discount for students?",
]


class Ticket(BaseModel):
    text: str


@app.get("/api/health")
def health():
    _, m = predict.load()
    return {"ok": True, "commit": COMMIT, "classes": LABELS, "trained_at": m["trained_at"]}


@app.get("/api/metrics")
def metrics():
    return predict.load()[1]


@app.get("/api/examples")
def examples():
    return EXAMPLES


@app.post("/api/classify")
def classify(t: Ticket):
    text = (t.text or "").strip()
    if len(text) < 3:
        raise HTTPException(400, "Type or paste a ticket first.")
    if len(text) > MAX_CHARS:
        raise HTTPException(400, f"Keep the ticket under {MAX_CHARS} characters.")
    return predict.classify(text)


@app.get("/")
def index():
    return FileResponse(os.path.join(BASE, "static", "index.html"))


app.mount("/static", StaticFiles(directory=os.path.join(BASE, "static")), name="static")

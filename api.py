from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ingest import DOCS_DIR, SUPPORTED, add_chunks, chunks_for_file
from rag_chat import answer, cited_hits
from search import collection
from fastapi.responses import RedirectResponse

MAX_UPLOAD_MB = 15

app = FastAPI(title="RAG Chatbot API")

@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    history: list[Message] = Field(default_factory=list, max_length=20)


class Source(BaseModel):
    number: int
    source: str
    location: str
    distance: float
    snippet: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    standalone_question: str


@app.get("/health")
def health():
    return {"status": "ok", "chunks": collection.count()}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    history = [m.model_dump() for m in req.history]  
    reply, hits, standalone = answer(history, req.question)
    sources = [
        Source(number=n, source=h["source"], location=h["location"],
               distance=round(h["distance"], 3), snippet=h["text"][:300])
        for n, h in cited_hits(reply, hits)
    ]
    return AskResponse(answer=reply, sources=sources, standalone_question=standalone)


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    name = Path(file.filename or "").name  
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED:
        raise HTTPException(400, f"Unsupported file type. Allowed: {sorted(SUPPORTED)}")

    limit = MAX_UPLOAD_MB * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"File too large (max {MAX_UPLOAD_MB} MB).")

    DOCS_DIR.mkdir(exist_ok=True)
    path = DOCS_DIR / name
    path.write_bytes(data)

    try:
        chunks = chunks_for_file(path)
    except Exception:
        path.unlink(missing_ok=True)
        raise HTTPException(422, "Could not read this file. It may be corrupted.")
    if not chunks:
        path.unlink(missing_ok=True)
        raise HTTPException(422, "No readable text found (image-only slides or empty file).")

    add_chunks(collection, chunks)
    return {"filename": name, "chunks_added": len(chunks), "total_chunks": collection.count()}
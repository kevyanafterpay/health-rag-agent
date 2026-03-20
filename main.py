import os
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from retrieval import retrieve, format_context
from llm import ask

app = FastAPI(title="Health Q&A Agent")

# Serve frontend
app.mount("/static", StaticFiles(directory="frontend"), name="static")


class ChatRequest(BaseModel):
    question: str
    model: str  # "openai" or "claude"


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]  # Topic titles used as sources


@app.get("/")
def root():
    return FileResponse("frontend/index.html")


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if req.model not in ("openai", "claude"):
        raise HTTPException(status_code=400, detail="model must be 'openai' or 'claude'")

    if not req.question.strip():
        raise HTTPException(status_code=400, detail="question cannot be empty")

    # Retrieve relevant chunks
    chunks = retrieve(req.question)
    context = format_context(chunks)
    source_titles = list({chunk["title"] for chunk in chunks})

    # Generate answer
    answer = ask(req.question, context, req.model)

    return ChatResponse(answer=answer, sources=source_titles)


@app.get("/health")
def health_check():
    return {"status": "ok"}

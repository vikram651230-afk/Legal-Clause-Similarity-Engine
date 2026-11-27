from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .engine import SimilarityEngine

STATIC = Path(__file__).parent / "static"
engine = SimilarityEngine()


@asynccontextmanager
async def lifespan(_: FastAPI):
    engine.load()
    yield


app = FastAPI(title="Legal Clause Similarity Engine", version="1.0.0", lifespan=lifespan,
              description="Semantic search over legal clauses (Word2Vec + cosine similarity).")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=5000, description="Legal clause, sentence or paragraph")
    top_k: int = Field(5, ge=1, le=50)
    clause_type: Optional[str] = Field(None, description="Restrict results to one clause type")
    min_score: float = Field(0.0, ge=-1.0, le=1.0)


class Match(BaseModel):
    rank: int
    clause_id: int
    clause_text: str
    clause_type: str
    similarity_score: float


class SearchResponse(BaseModel):
    query: str
    top_k: int
    results: List[Match]
    vocab_coverage: float
    known_tokens: int
    tokens: int
    warning: Optional[str] = None


@app.get("/api/health")
def health():
    return {"status": "ok", **engine.stats()}


@app.get("/api/clause-types")
def clause_types():
    return {"clause_types": engine.clause_types}


@app.post("/api/search", response_model=SearchResponse)
def search(req: SearchRequest):
    if not req.query.strip():
        raise HTTPException(422, "Query is empty")
    results, info = engine.search(req.query, req.top_k, req.clause_type, req.min_score)
    warning = None
    if info["known_tokens"] == 0:
        warning = "None of the words in the query appear in the model vocabulary."
    elif info["vocab_coverage"] < 0.5:
        warning = "Less than half of the query words are known to the model; results may be unreliable."
    elif results and results[0]["similarity_score"] < 0.6:
        warning = "Low similarity: the query may be outside the legal domain covered by the dataset."
    return SearchResponse(query=req.query, top_k=req.top_k, results=results,
                          vocab_coverage=info["vocab_coverage"], known_tokens=info["known_tokens"],
                          tokens=info["tokens"], warning=warning)


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")

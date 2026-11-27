<<<<<<< HEAD
# Legal Clause Similarity Engine (FastAPI)

Semantic search over legal clauses. Pipeline (same as your notebook):
text -> lowercase / strip punctuation -> tokens -> Word2Vec (skip-gram, 200-d) -> mean-pooled clause vector -> cosine similarity -> Top-K.

## Run

```bash
pip install -r requirements.txt
# Option A (recommended): put the pickle exported from your notebook in data/
#   data/legal_similarity_engine.pkl
# Option B: do nothing. On first start the model is trained from data/legal_docs.csv
#   (a few minutes) and cached to data/legal_similarity_engine.pkl.
uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000 for the UI and http://localhost:8000/docs for the Swagger API.

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/search` | `{"query": "...", "top_k": 5, "clause_type": null, "min_score": 0}` -> ranked clauses with similarity scores |
| GET | `/api/clause-types` | clause types for the filter dropdown |
| GET | `/api/health` | status and model statistics |

Example:

```bash
curl -X POST localhost:8000/api/search -H "Content-Type: application/json" \
  -d '{"query":"The tenant may terminate the agreement with thirty days written notice.","top_k":3}'
```

## Notes
- Exact-duplicate clauses are removed from results.
- The response includes `vocab_coverage` and a `warning` when the query is mostly out-of-vocabulary or scores low (e.g. non-legal text).
- Word2Vec is trained only on this dataset, so it cannot capture synonyms it has not seen. If accuracy on unseen wording matters for the assessment, swap `_embed` for a sentence-transformer (e.g. `all-MiniLM-L6-v2`); the rest of the app stays unchanged.
=======
# Legal-Clause-Similarity-Engine
>>>>>>> 29e421dfb0d9c5e2da06d5de024f46e9a746697d

"""Legal Clause Similarity Engine - same pipeline as the notebook:
lowercase -> strip punctuation -> tokenise -> Word2Vec (skip-gram) -> mean-pooled
clause vectors -> cosine similarity -> Top-K.

If data/legal_similarity_engine.pkl (exported from the notebook) exists it is
loaded; otherwise the model is trained from data/legal_docs.csv with the
notebook's hyper-parameters and cached to that pickle path.
"""
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PKL_PATH = DATA_DIR / "legal_similarity_engine.pkl"
CSV_PATH = DATA_DIR / "legal_docs.csv"

# Notebook hyper-parameters
VECTOR_SIZE, WINDOW, MIN_COUNT, EPOCHS = 200, 5, 2, 20


def preprocess_text(text):
    if text is None:
        return []
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.split()


class SimilarityEngine:
    def __init__(self):
        self.w2v = None
        self.matrix = None  # L2-normalised clause vectors
        self.meta = []      # dicts: clause_id, clause_text, clause_type
        self.source = ""

    # ---------- loading / training ----------
    def load(self):
        if PKL_PATH.exists():
            with open(PKL_PATH, "rb") as f:
                pkg = pickle.load(f)
            self.w2v = pkg["word2vec_model"]
            vecs = np.asarray(pkg["clause_vectors"], dtype=np.float32)
            self.meta = pkg["metadata"]
            self.source = "pickle (notebook export)"
        else:
            vecs = self._train_from_csv()
            self.source = "trained from CSV"
        self.matrix = self._normalise(vecs)
        return self

    def _train_from_csv(self):
        from gensim.models import Word2Vec

        df = pd.read_csv(CSV_PATH)
        df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
        df = df.dropna(subset=["clause_text"]).reset_index(drop=True)
        df["clause_id"] = df.index
        tokens = df["clause_text"].apply(preprocess_text)
        self.w2v = Word2Vec(
            sentences=tokens.tolist(), vector_size=VECTOR_SIZE, window=WINDOW,
            min_count=MIN_COUNT, workers=4, sg=1, negative=10, epochs=EPOCHS, seed=42,
        )
        vecs = np.array([self._embed(t) for t in tokens], dtype=np.float32)
        self.meta = df[["clause_id", "clause_text", "clause_type"]].to_dict(orient="records")
        with open(PKL_PATH, "wb") as f:
            pickle.dump({
                "word2vec_model": self.w2v, "clause_vectors": vecs,
                "metadata": self.meta, "vector_size": self.w2v.vector_size,
            }, f, protocol=pickle.HIGHEST_PROTOCOL)
        return vecs

    # ---------- embedding / search ----------
    def _embed(self, tokens):
        vecs = [self.w2v.wv[w] for w in tokens if w in self.w2v.wv]
        if not vecs:
            return np.zeros(self.w2v.vector_size, dtype=np.float32)
        return np.mean(vecs, axis=0)

    @staticmethod
    def _normalise(m):
        n = np.linalg.norm(m, axis=1, keepdims=True)
        n[n == 0] = 1
        return (m / n).astype(np.float32)

    @property
    def clause_types(self):
        return sorted({str(m["clause_type"]) for m in self.meta if m["clause_type"]})

    def stats(self):
        return {"clauses": len(self.meta), "vocab_size": len(self.w2v.wv),
                "vector_size": self.w2v.vector_size, "clause_types": len(self.clause_types),
                "model_source": self.source}

    def search(self, query, top_k=5, clause_type=None, min_score=0.0):
        tokens = preprocess_text(query)
        known = [t for t in tokens if t in self.w2v.wv]
        coverage = len(known) / len(tokens) if tokens else 0.0
        info = {"tokens": len(tokens), "known_tokens": len(known),
                "vocab_coverage": round(coverage, 3)}
        if not known:
            return [], info

        q = self._embed(tokens)
        q = q / np.linalg.norm(q)
        sims = self.matrix @ q

        if clause_type:
            mask = np.array([m["clause_type"] == clause_type for m in self.meta])
            sims = np.where(mask, sims, -2.0)

        results, seen = [], set()
        for idx in np.argsort(-sims):
            s = float(sims[idx])
            if s < min_score or s <= -2.0:
                break
            m = self.meta[idx]
            key = str(m["clause_text"]).strip().lower()
            if key in seen:  # drop exact duplicate clauses
                continue
            seen.add(key)
            results.append({"rank": len(results) + 1, "clause_id": int(m["clause_id"]),
                            "clause_text": str(m["clause_text"]).strip(),
                            "clause_type": str(m["clause_type"]),
                            "similarity_score": round(s, 4)})
            if len(results) >= top_k:
                break
        return results, info

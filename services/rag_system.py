from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pickle
import math
import re
from collections import Counter

try:
    import joblib  # type: ignore
except Exception:  # pragma: no cover
    joblib = None

try:
    from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore
    from sklearn.metrics.pairwise import cosine_similarity  # type: ignore
except Exception:  # pragma: no cover
    TfidfVectorizer = None  # type: ignore
    cosine_similarity = None  # type: ignore


@dataclass(frozen=True)
class RetrievedChunk:
    source_id: str
    source_path: str
    score: float
    text: str


class RAGSystem:
    """
    Lightweight, no-paid-API RAG using classic ML:
      - Chunk your text/markdown docs
      - TF-IDF vectorizer
      - Cosine similarity retrieval

    Put docs in: ./data/knowledge_base/*.txt or *.md
    """

    def __init__(self) -> None:
        self.kb_dir = Path(os.getenv("KB_DIR", "data/knowledge_base"))
        self.index_dir = Path(os.getenv("RAG_INDEX_DIR", "data/rag_index"))
        self.index_dir.mkdir(parents=True, exist_ok=True)

        # sklearn mode
        self._vectorizer: Any | None = None
        self._matrix: Any | None = None

        # pure-python fallback mode
        self._idf: dict[str, float] | None = None
        self._doc_vecs: list[dict[str, float]] | None = None

        self._chunks: list[dict[str, Any]] = []

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        # Simple tokenizer good enough for learning projects
        text = text.lower()
        return re.findall(r"[a-z0-9_]{2,}", text)

    def _read_docs(self) -> list[tuple[str, str]]:
        if not self.kb_dir.exists():
            return []

        docs: list[tuple[str, str]] = []
        for p in sorted(self.kb_dir.rglob("*")):
            if p.is_dir():
                continue
            if p.suffix.lower() not in {".txt", ".md"}:
                continue
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            if text.strip():
                docs.append((str(p), text))
        return docs

    @staticmethod
    def _chunk_text(text: str, *, chunk_size: int = 900, overlap: int = 120) -> list[str]:
        text = "\n".join([line.rstrip() for line in text.splitlines()]).strip()
        if not text:
            return []

        chunks: list[str] = []
        start = 0
        while start < len(text):
            end = min(len(text), start + chunk_size)
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            if end >= len(text):
                break
            start = max(0, end - overlap)
        return chunks

    def build_or_load(self) -> None:
        # If joblib is not installed, we still work by using pickle.
        use_joblib = joblib is not None

        if TfidfVectorizer is not None:
            vec_path = self.index_dir / (
                "tfidf_vectorizer.joblib" if use_joblib else "tfidf_vectorizer.pkl"
            )
            mat_path = self.index_dir / ("tfidf_matrix.joblib" if use_joblib else "tfidf_matrix.pkl")
            chunks_path = self.index_dir / ("chunks.joblib" if use_joblib else "chunks.pkl")
        else:
            # fallback index files
            vec_path = self.index_dir / "tfidf_fallback_idf.pkl"
            mat_path = self.index_dir / "tfidf_fallback_docvecs.pkl"
            chunks_path = self.index_dir / "chunks.pkl"

        if vec_path.exists() and mat_path.exists() and chunks_path.exists():
            if TfidfVectorizer is not None:
                if use_joblib:
                    self._vectorizer = joblib.load(vec_path)
                    self._matrix = joblib.load(mat_path)
                    self._chunks = joblib.load(chunks_path)
                else:
                    self._vectorizer = pickle.loads(vec_path.read_bytes())
                    self._matrix = pickle.loads(mat_path.read_bytes())
                    self._chunks = pickle.loads(chunks_path.read_bytes())
            else:
                self._idf = pickle.loads(vec_path.read_bytes())
                self._doc_vecs = pickle.loads(mat_path.read_bytes())
                self._chunks = pickle.loads(chunks_path.read_bytes())
            return

        docs = self._read_docs()
        self._chunks = []
        texts: list[str] = []

        for doc_path, doc_text in docs:
            for i, chunk in enumerate(self._chunk_text(doc_text)):
                source_id = f"{doc_path}#chunk={i}"
                self._chunks.append(
                    {"source_id": source_id, "source_path": doc_path, "text": chunk}
                )
                texts.append(chunk)

        if TfidfVectorizer is not None:
            self._vectorizer = TfidfVectorizer(stop_words="english", max_features=50_000)
            self._matrix = self._vectorizer.fit_transform(texts) if texts else None

            if use_joblib:
                joblib.dump(self._vectorizer, vec_path)
                joblib.dump(self._matrix, mat_path)
                joblib.dump(self._chunks, chunks_path)
            else:
                vec_path.write_bytes(pickle.dumps(self._vectorizer))
                mat_path.write_bytes(pickle.dumps(self._matrix))
                chunks_path.write_bytes(pickle.dumps(self._chunks))
        else:
            # Pure-python TF-IDF index
            tokenized = [self._tokenize(t) for t in texts]
            n_docs = len(tokenized)
            df: Counter[str] = Counter()
            for toks in tokenized:
                df.update(set(toks))

            self._idf = {term: math.log((1 + n_docs) / (1 + freq)) + 1.0 for term, freq in df.items()}
            self._doc_vecs = []
            for toks in tokenized:
                tf = Counter(toks)
                vec: dict[str, float] = {}
                for term, f in tf.items():
                    idf = self._idf.get(term)
                    if idf is None:
                        continue
                    vec[term] = float(f) * idf
                self._doc_vecs.append(vec)

            vec_path.write_bytes(pickle.dumps(self._idf))
            mat_path.write_bytes(pickle.dumps(self._doc_vecs))
            chunks_path.write_bytes(pickle.dumps(self._chunks))

    def retrieve(self, query: str, *, top_k: int = 4) -> list[RetrievedChunk]:
        if not query.strip():
            return []
        if self._vectorizer is None:
            self.build_or_load()
        if not self._chunks:
            return []

        if TfidfVectorizer is not None and self._vectorizer is not None and self._matrix is not None:
            q = self._vectorizer.transform([query])
            sims = cosine_similarity(q, self._matrix).ravel()
            top_idx = sims.argsort()[::-1][:top_k]
            get_score = lambda i: float(sims[i])  # noqa: E731
        else:
            # fallback scoring (cosine over sparse dict vectors)
            if not self._idf or not self._doc_vecs:
                return []

            q_toks = self._tokenize(query)
            q_tf = Counter(q_toks)
            q_vec: dict[str, float] = {
                term: float(f) * self._idf.get(term, 0.0) for term, f in q_tf.items()
            }

            def dot(a: dict[str, float], b: dict[str, float]) -> float:
                if len(a) > len(b):
                    a, b = b, a
                return sum(v * b.get(k, 0.0) for k, v in a.items())

            def norm(a: dict[str, float]) -> float:
                return math.sqrt(sum(v * v for v in a.values()))

            qn = norm(q_vec) or 1e-9
            scores: list[float] = []
            for dv in self._doc_vecs:
                dn = norm(dv) or 1e-9
                scores.append(dot(q_vec, dv) / (qn * dn))

            top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
            get_score = lambda i: float(scores[i])  # noqa: E731

        results: list[RetrievedChunk] = []
        for idx in top_idx:
            score = get_score(int(idx))
            if score <= 0.0:
                continue
            ch = self._chunks[int(idx)]
            results.append(
                RetrievedChunk(
                    source_id=ch["source_id"],
                    source_path=ch["source_path"],
                    score=score,
                    text=ch["text"],
                )
            )
        return results


rag = RAGSystem()
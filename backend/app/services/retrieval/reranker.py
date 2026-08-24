"""
Reranking stage. For this MVP, reranking = dedup (near-identical chunks) +
selecting the top-N by fused RRF score, staying within the token budget. A
cross-encoder reranker would improve precision further but requires a model
download and adds latency; the interface below is written so one can be
dropped in later (see CrossEncoderReranker stub) without touching callers.
"""
from __future__ import annotations

from app.services.retrieval.retriever import RetrievedChunk
from app.utils.hashing import sha256_text
from app.utils.tokens import count_tokens


class Reranker:
    def rerank(
        self, chunks: list[RetrievedChunk], top_k: int, max_context_tokens: int
    ) -> list[RetrievedChunk]:
        seen_hashes: set[str] = set()
        deduped: list[RetrievedChunk] = []
        for c in chunks:
            h = sha256_text(c.text.strip().lower())
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            deduped.append(c)

        selected: list[RetrievedChunk] = []
        token_budget = max_context_tokens
        for c in deduped[: top_k * 3]:  # cap scan window
            if len(selected) >= top_k:
                break
            t = count_tokens(c.text)
            if t > token_budget and selected:
                continue
            selected.append(c)
            token_budget -= t

        return selected


class CrossEncoderReranker(Reranker):
    """Optional stronger reranker using a cross-encoder model. Not wired in by
    default in this MVP (requires an extra model download); swap this in for
    `Reranker` in api/v1/chat.py if you want higher precision at the cost of
    latency."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, chunks, top_k, max_context_tokens, query: str = ""):  # type: ignore[override]
        if not chunks or not query:
            return super().rerank(chunks, top_k, max_context_tokens)
        model = self._get_model()
        pairs = [(query, c.text) for c in chunks]
        scores = model.predict(pairs)
        for c, s in zip(chunks, scores):
            c.fused_score = float(s)
        chunks.sort(key=lambda c: c.fused_score, reverse=True)
        return super().rerank(chunks, top_k, max_context_tokens)

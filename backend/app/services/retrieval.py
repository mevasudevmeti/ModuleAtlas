from time import perf_counter

from app.schemas.search import RankedChunk, SearchRequest, SearchResponse
from app.services.embeddings.factory import create_embedding_service
from app.services.knowledge_store import KnowledgeStore, SearchHit

RRF_CONSTANT = 60
HYBRID_DEPTH = 50


def fuse(keyword: list[SearchHit], vector: list[SearchHit], top_k: int) -> list[RankedChunk]:
    """Use one-based ranks so the two score scales never need calibration."""
    keyword_ranks = {hit.chunk.chunk_id: i for i, hit in enumerate(keyword, 1)}
    vector_ranks = {hit.chunk.chunk_id: i for i, hit in enumerate(vector, 1)}
    chunks = {hit.chunk.chunk_id: hit.chunk for hit in keyword + vector}
    scores = {
        key: sum(1 / (RRF_CONSTANT + ranks[key])
                 for ranks in (keyword_ranks, vector_ranks) if key in ranks)
        for key in chunks
    }
    ordered = sorted(chunks, key=lambda key: (-scores[key], key))
    return [
        RankedChunk(
            rank=rank, chunk=chunks[key], score=scores[key],
            keyword_rank=keyword_ranks.get(key), vector_rank=vector_ranks.get(key),
        )
        for rank, key in enumerate(ordered[:top_k], 1)
    ]


def retrieve(request: SearchRequest, *, store: KnowledgeStore | None = None) -> SearchResponse:
    start = perf_counter()
    hybrid = request.strategy == "hybrid"
    limit = max(request.top_k, HYBRID_DEPTH) if hybrid else request.top_k
    embedding = None
    if request.strategy != "keyword":
        embedding = create_embedding_service().embed(request.query)
    if store is None:
        store = KnowledgeStore()
    keyword, vector = store.candidates(
        keywords=request.query if request.strategy != "vector" else None,
        embedding=embedding,
        filters=request,
        limit=limit,
    )
    if hybrid:
        results = fuse(keyword, vector, request.top_k)
    else:
        hits = keyword if request.strategy == "keyword" else vector
        results = [
            RankedChunk(rank=rank, chunk=hit.chunk, score=hit.score)
            for rank, hit in enumerate(hits, 1)
        ]
    return SearchResponse(
        strategy=request.strategy,
        top_k=request.top_k,
        results=results,
        latency_ms=round((perf_counter() - start) * 1000, 2),
        embedding_ms=embedding.latency_ms if embedding else None,
        model=embedding.model if embedding else None,
        revision=embedding.revision if embedding else None,
        candidate_limit=limit,
        rrf_constant=RRF_CONSTANT if hybrid else None,
    )

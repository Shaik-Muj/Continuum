"""Services for generating embeddings and performing semantic retrieval."""

from core import reranker
from core.config import settings
from core.embedding import embedding_model
from core.chromadb import collection
from models import Memory, SearchResult


DEFAULT_TOP_K = 5
DEFAULT_SIMILARITY_THRESHOLD = 0.4


if settings.RERANKER_MODEL:
    reranker.use_model(settings.RERANKER_MODEL)
    # Load at startup, so a wrong path fails here rather than on the first search.
    reranker.load()


def store_embedding(
    memory_id: int,
    user_id: int,
    text: str,
) -> None:
    """
    Generate an embedding for a memory and store it in ChromaDB.

    Args:
        memory_id: ID of the memory in PostgreSQL.
        user_id: ID of the memory owner.
        text: Memory content.
    """

    vector = embedding_model.embed([text])[0]

    collection.add(
        ids=[str(memory_id)],
        documents=[text],
        embeddings=[vector],
        metadatas=[
            {
                "memory_id": memory_id,
                "user_id": user_id,
            }
        ],
    )


def delete_embedding(memory_id: int) -> None:
    """
    Remove a memory's embedding from ChromaDB.

    Args:
        memory_id: ID of the memory in PostgreSQL.
    """

    collection.delete(
        ids=[str(memory_id)],
    )


def find_similar_memories(
    query: str,
    user_id: int,
    top_k: int = DEFAULT_TOP_K,
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> list[SearchResult]:
    """
    Find semantically similar memories belonging to a specific user.

    BGE candidates below the similarity threshold are discarded. If
    RERANKER_MODEL is set, the top RERANK_CANDIDATES are re-sorted by the
    cross-encoder and its scores are returned (source "reranker"; raw
    logits for MiniLM models, not cosine similarities). If RERANK_MIN_SCORE
    is also set, results the reranker scores below it are dropped.

    Args:
        query: Search query.
        user_id: ID of the user.
        top_k: Maximum number of results to return.
        threshold: Minimum BGE similarity score required.

    Returns:
        Ranked semantic search results.
    """

    query_embedding = embedding_model.embed_query(query)

    candidates = (
        max(top_k, settings.RERANK_CANDIDATES)
        if settings.RERANKER_MODEL
        else top_k
    )

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=candidates,
        where={"user_id": user_id},
    )

    if not results["ids"]:
        return []

    # Chroma's documents are the memory texts that were embedded. Memories
    # are never edited in place, so they match PostgreSQL.
    kept = [
        (int(memory_id), document, 1 - distance)
        for memory_id, document, distance in zip(
            results["ids"][0],
            results["documents"][0],
            results["distances"][0],
        )
        if 1 - distance >= threshold
    ]

    if not settings.RERANKER_MODEL or not kept:
        return [
            SearchResult(memory_id=memory_id, score=score)
            for memory_id, _, score in kept[:top_k]
        ]

    rerank_scores = reranker.rerank(
        query=query,
        documents=[document for _, document, _ in kept],
    )

    reranked = sorted(
        zip(kept, rerank_scores),
        key=lambda item: item[1],
        reverse=True,
    )

    min_score = settings.RERANK_MIN_SCORE

    return [
        SearchResult(
            memory_id=memory_id,
            score=float(rerank_score),
            source="reranker",
        )
        for (memory_id, _, _), rerank_score in reranked[:top_k]
        if min_score is None or rerank_score >= min_score
    ]


def reindex_memories(memories: list[Memory]) -> None:
    """
    Rebuild ChromaDB embeddings from PostgreSQL memories.

    Args:
        memories: Memories retrieved from PostgreSQL.
    """

    if not memories:
        return

    for memory in memories:
        store_embedding(
            memory_id=memory.id,
            user_id=memory.user_id,
            text=memory.content,
        )
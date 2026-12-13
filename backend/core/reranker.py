"""Cross-encoder reranker for semantic memory retrieval."""

from sentence_transformers import CrossEncoder


DEFAULT_MODEL_NAME = "BAAI/bge-reranker-base"

model_name = DEFAULT_MODEL_NAME

# Loaded on first use (or by load()), so use_model() can pick another model first.
_reranker: CrossEncoder | None = None


def use_model(name_or_path: str) -> None:
    """
    Choose the cross-encoder that rerank() loads.

    Args:
        name_or_path: Hugging Face model ID in the local cache, or a local
            folder saved with CrossEncoder.save() (e.g. a fine-tuned model).
    """

    global model_name, _reranker

    model_name = name_or_path
    _reranker = None


def load() -> CrossEncoder:
    """
    Load the chosen cross-encoder if it isn't loaded yet.

    Returns:
        The loaded model.
    """

    global _reranker

    if _reranker is None:
        _reranker = CrossEncoder(
            model_name,
            local_files_only=True,
        )

    return _reranker


def rerank(
    query: str,
    documents: list[str],
) -> list[float]:
    """
    Score documents for relevance to a query.

    Args:
        query: User's search query.
        documents: Candidate memories retrieved by semantic search.

    Returns:
        Relevance score for each document, in the same order.
    """

    if not documents:
        return []

    pairs = [
        [query, document]
        for document in documents
    ]

    scores = load().predict(pairs)

    return scores.tolist()

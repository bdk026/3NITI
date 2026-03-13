"""
Retrieve data from Qdrant DB based on input string similarity search.
Requires: pip install qdrant-client sentence-transformers
"""

import argparse
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from sentence_transformers import SentenceTransformer


def create_embedding(text: str, model: SentenceTransformer) -> list[float]:
    """Convert input string to embedding vector."""
    return model.encode(text).tolist()


def search_qdrant(
    query: str,
    collection_name: str = "wlogs",
    host: str = "localhost",
    port: int = 6333,
    limit: int = 5,
    score_threshold: float | None = None,
    model_name: str = "BAAI/bge-base-en",
) -> list[dict]:
    """
    Perform similarity search in Qdrant based on input string.

    Args:
        query: Input string to search for
        collection_name: Qdrant collection name
        host: Qdrant server host
        port: Qdrant server port
        limit: Max number of results to return
        score_threshold: Optional minimum similarity score (0-1 for cosine)
        model_name: Sentence transformer model for embedding

    Returns:
        List of search results with score and payload
    """
    # Initialize embedding model (cached after first load)
    model = SentenceTransformer(model_name)

    # Convert query string to vector
    query_vector = create_embedding(query, model)

    # Connect to Qdrant
    client = QdrantClient(host=host, port=port)

    # Build search parameters
    search_params = {
        "collection_name": collection_name,
        "query_vector": query_vector,
        "limit": limit,
    }
    if score_threshold is not None:
        search_params["score_threshold"] = score_threshold

    # Execute similarity search
    hits = client.search(**search_params)

    # Format results
    results = []
    for hit in hits:
        results.append({
            "id": hit.id,
            "score": hit.score,
            "payload": hit.payload or {},
        })
    return results


def main():
    parser = argparse.ArgumentParser(description="Qdrant string similarity search")
    parser.add_argument("query", type=str, help="Input string to search for")
    parser.add_argument("--collection", "-c", default="wlogs", help="Collection name")
    parser.add_argument("--host", default="localhost", help="Qdrant host")
    parser.add_argument("--port", "-p", type=int, default=6333, help="Qdrant port")
    parser.add_argument("--limit", "-n", type=int, default=5, help="Max results")
    parser.add_argument("--threshold", "-t", type=float, default=None, help="Min similarity score")
    parser.add_argument("--model", "-m", default="BAAI/bge-base-en", help="Embedding model")
    args = parser.parse_args()

    results = search_qdrant(
        query=args.query,
        collection_name=args.collection,
        host=args.host,
        port=args.port,
        limit=args.limit,
        score_threshold=args.threshold,
        model_name=args.model,
    )

    print(f"Query: '{args.query}'")
    print(f"Found {len(results)} result(s):\n")
    for i, r in enumerate(results, 1):
        print(f"{i}. Score: {r['score']:.4f}")
        print(f"   ID: {r['id']}")
        print(f"   Payload: {r['payload']}")
        print()


if __name__ == "__main__":
    main()

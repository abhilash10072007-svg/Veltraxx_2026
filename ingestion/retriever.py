
import json
from pathlib import Path

import faiss
import numpy as np
import ollama


# ============================================================
# CONFIGURATION
# ============================================================

INDEX_DIR = Path("data/processed/vector_store")

EMBEDDING_MODEL = "nomic-embed-text"


# ============================================================
# LOAD ALL DOCUMENT VECTOR STORES
# ============================================================

def load_all_vector_stores():

    if not INDEX_DIR.exists():
        raise FileNotFoundError(
            "Vector store directory not found."
        )

    vector_stores = []

    for document_dir in INDEX_DIR.iterdir():

        if not document_dir.is_dir():
            continue

        index_path = document_dir / "index.faiss"
        metadata_path = document_dir / "metadata.json"

        if not index_path.exists():
            continue

        if not metadata_path.exists():
            continue

        index = faiss.read_index(
            str(index_path)
        )

        with open(
            metadata_path,
            "r",
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        chunks = metadata.get("chunks", [])

        if index.ntotal != len(chunks):

            raise ValueError(
                f"Index and metadata mismatch: {document_dir.name}"
            )

        if index.ntotal == 0:
            continue

        vector_stores.append({
            "document_id": metadata.get(
                "document_id",
                document_dir.name
            ),
            "document_name": metadata.get(
                "original_filename",
                metadata.get("document_name")
            ),
            "index": index,
            "chunks": chunks
        })

    if not vector_stores:

        raise FileNotFoundError(
            "No valid document vector stores found."
        )

    return vector_stores


# ============================================================
# GENERATE QUERY EMBEDDING
# ============================================================

def generate_query_embedding(query: str):

    response = ollama.embed(
        model=EMBEDDING_MODEL,
        input="search_query: " + query
    )

    query_vector = np.array(
        response["embeddings"],
        dtype=np.float32
    )

    if query_vector.ndim != 2:
        raise ValueError(
            "Invalid query embedding dimensions."
        )

    if not np.isfinite(query_vector).all():
        raise ValueError(
            "Query embedding contains invalid values."
        )

    faiss.normalize_L2(query_vector)

    return query_vector


# ============================================================
# DYNAMIC MULTI-DOCUMENT RETRIEVAL
# ============================================================

def retrieve_chunks(
    query: str,
    top_k: int = 5
):

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    vector_stores = load_all_vector_stores()

    query_vector = generate_query_embedding(query)

    all_results = []

    # --------------------------------------------------------
    # Search every document index
    # --------------------------------------------------------

    for store in vector_stores:

        index = store["index"]
        chunks = store["chunks"]

        search_k = min(
            index.ntotal,
            max(top_k * 3, 10)
        )

        scores, indices = index.search(
            query_vector,
            search_k
        )

        for score, idx in zip(
            scores[0],
            indices[0]
        ):

            if idx == -1:
                continue

            chunk = chunks[idx]

            # Skip visual references in text retrieval.
            if chunk.get("chunk_type") == "visual_reference":
                continue

            all_results.append({

                "score": float(score),

                "chunk_id": chunk.get("chunk_id"),

                "document_id": store["document_id"],

                "document": store["document_name"],

                "page": chunk.get("page_number"),

                "section": chunk.get("section"),

                "chunk_type": chunk.get("chunk_type"),

                "content": chunk.get("content"),

                "metadata": chunk.get("metadata", {})

            })

    # --------------------------------------------------------
    # Combine and rank results from all documents
    # --------------------------------------------------------

    all_results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    # --------------------------------------------------------
    # Remove duplicate chunks
    # --------------------------------------------------------

    unique_results = []
    seen_chunks = set()

    for result in all_results:

        unique_key = (
            result["document_id"],
            result["chunk_id"]
        )

        if unique_key in seen_chunks:
            continue

        seen_chunks.add(unique_key)

        unique_results.append(result)

        if len(unique_results) >= top_k:
            break

    return unique_results


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    query = (
        "What is the order code for the "
        "LM324 in a plastic DIP package?"
    )

    print("QUERY:", query)

    stores = load_all_vector_stores()

    print("\nDOCUMENTS LOADED:", len(stores))

    for store in stores:

        print(
            store["document_id"],
            "->",
            store["index"].ntotal,
            "vectors"
        )

    results = retrieve_chunks(
        query,
        top_k=5
    )

    print("\nRETRIEVED RESULTS")

    for rank, result in enumerate(
        results,
        start=1
    ):

        print("\n" + "=" * 55)

        print("Rank:", rank)

        print(
            "Similarity:",
            round(result["score"], 4)
        )

        print("Chunk ID:", result["chunk_id"])

        print("Document ID:", result["document_id"])

        print("Document:", result["document"])

        print("Page:", result["page"])

        print("Section:", result["section"])

        print("Type:", result["chunk_type"])

        print("\nContent:")

        print(result["content"])

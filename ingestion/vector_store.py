
import json
from pathlib import Path

import faiss
import numpy as np
import ollama


# ============================================================
# CONFIGURATION
# ============================================================

CHUNKS_DIR = Path("data/processed/chunks")

INDEX_DIR = Path("data/processed/vector_store")

EMBEDDING_MODEL = "nomic-embed-text"

BATCH_SIZE = 32


# ============================================================
# LOAD CHUNKS
# ============================================================

def load_chunks(chunks_path: str):

    chunks_path = Path(chunks_path)

    if not chunks_path.exists():
        raise FileNotFoundError(
            f"Chunks file not found: {chunks_path}"
        )

    with open(
        chunks_path,
        "r",
        encoding="utf-8"
    ) as file:

        dataset = json.load(file)

    chunks = dataset.get("chunks", [])

    valid_chunks = [
        chunk for chunk in chunks
        if chunk.get("content", "").strip()
    ]

    if not valid_chunks:
        raise ValueError(
            "No valid chunks found."
        )

    return dataset, valid_chunks


# ============================================================
# GENERATE EMBEDDINGS
# ============================================================

def generate_embeddings(chunks):

    all_embeddings = []

    for start in range(0, len(chunks), BATCH_SIZE):

        batch = chunks[start:start + BATCH_SIZE]

        texts = [
            "search_document: " + chunk["content"]
            for chunk in batch
        ]

        response = ollama.embed(
            model=EMBEDDING_MODEL,
            input=texts
        )

        embeddings = np.array(
            response["embeddings"],
            dtype=np.float32
        )

        if embeddings.ndim != 2:
            raise ValueError(
                "Invalid embedding dimensions returned by Ollama."
            )

        if not np.isfinite(embeddings).all():
            raise ValueError(
                "Embedding contains invalid numerical values."
            )

        all_embeddings.append(embeddings)

        print(
            f"Embedded "
            f"{min(start + BATCH_SIZE, len(chunks))}"
            f"/{len(chunks)} chunks"
        )

    vectors = np.vstack(all_embeddings)

    faiss.normalize_L2(vectors)

    return vectors


# ============================================================
# BUILD DOCUMENT-SPECIFIC VECTOR STORE
# ============================================================

def build_vector_store(chunks_path: str):

    INDEX_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nLoading chunks...")

    dataset, chunks = load_chunks(chunks_path)

    document_id = dataset.get("document_id")

    if not document_id:

        document_id = Path(chunks_path).stem.replace(
            "_chunks", ""
        )

    print("Document ID:", document_id)
    print("Total chunks:", len(chunks))

    print("\nGenerating embeddings...")

    vectors = generate_embeddings(chunks)

    print("\nCreating FAISS index...")

    dimension = vectors.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(vectors)

    # --------------------------------------------------------
    # Document-specific storage paths
    # --------------------------------------------------------

    document_index_dir = INDEX_DIR / document_id

    document_index_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    index_path = document_index_dir / "index.faiss"

    metadata_path = document_index_dir / "metadata.json"

    # --------------------------------------------------------
    # Save FAISS index
    # --------------------------------------------------------

    faiss.write_index(
        index,
        str(index_path)
    )

    # --------------------------------------------------------
    # Save corresponding metadata
    # --------------------------------------------------------

    metadata = {
        "document_id": document_id,
        "document_name": dataset.get("document_name"),
        "original_filename": dataset.get("original_filename"),
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dimension": dimension,
        "total_vectors": index.ntotal,
        "chunks": chunks
    }

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\nVECTOR STORE CREATED")
    print("------------------------------")
    print("Document ID:", document_id)
    print("Vectors:", index.ntotal)
    print("Dimensions:", dimension)
    print("Index:", index_path)
    print("Metadata:", metadata_path)

    return {
        "document_id": document_id,
        "total_vectors": index.ntotal,
        "dimension": dimension,
        "index_path": str(index_path),
        "metadata_path": str(metadata_path)
    }


# ============================================================
# BUILD INDEX FOR EVERY UPLOADED DOCUMENT
# ============================================================

def build_all_vector_stores():

    chunk_files = list(
        CHUNKS_DIR.glob("*_chunks.json")
    )

    if not chunk_files:

        raise FileNotFoundError(
            "No chunk files found."
        )

    results = []

    for chunks_path in chunk_files:

        print("\n================================")
        print("Processing:", chunks_path.name)
        print("================================")

        result = build_vector_store(
            str(chunks_path)
        )

        results.append(result)

    return results


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    results = build_all_vector_stores()

    print("\nALL VECTOR STORES CREATED")

    for result in results:

        print(
            result["document_id"],
            "->",
            result["total_vectors"],
            "vectors"
        )


import json
import re
from pathlib import Path

import faiss
import numpy as np
import ollama
from rank_bm25 import BM25Okapi

from ingestion.document_registry import list_documents
from ingestion.exact_lookup import (
    extract_family_identifiers,
    extract_part_number,
    matches_exact_part,
)


# ============================================================
# CONFIGURATION
# ============================================================

VECTOR_STORE_DIR = Path("data/processed/vector_store")
PROCESSED_DIR = Path("data/processed")

EMBEDDING_MODEL = "nomic-embed-text"

RRF_K = 60
DENSE_CANDIDATES = 30
BM25_CANDIDATES = 30


# ============================================================
# QUESTION INTENT
# ============================================================

def is_pinout_query(query):
    query = str(query).lower()

    phrases = [
        "pinout",
        "pin configuration",
        "pin diagram",
        "pin assignment",
        "pin function",
        "pin mapping",
        "pin description",
        "pin connections",
        "function of pin",
        "functions of pins",
        "what does pin",
        "what is pin",
        "which pin",
        "identify pins",
    ]

    if any(phrase in query for phrase in phrases):
        return True

    return bool(
        re.search(r"\bpin\s*[-#]?\s*\d+\b", query)
    )


# ============================================================
# TOKENIZATION
# ============================================================

def tokenize(text):
    raw_tokens = re.findall(
        r"[a-z0-9]+",
        str(text).lower(),
    )

    tokens = []

    for token in raw_tokens:
        tokens.append(token)

        match = re.fullmatch(
            r"(lm|sa)(\d+)([a-z]*)",
            token,
        )

        if match:
            family, number, suffix = match.groups()

            tokens.append(f"{family}{number}")

            if suffix:
                tokens.append(
                    f"{family}{number}{suffix[0]}"
                )

    return tokens


# ============================================================
# PACKAGE MATCHING
# ============================================================

def package_matches(description, query):
    description = str(description).lower()
    query = str(query).lower()

    if "plastic" in query and "dip" in query:
        return (
            "plastic" in description
            and (
                "dual in-line" in description
                or "dual-in-line" in description
                or "dip" in description
            )
        )

    if "ceramic" in query and "dip" in query:
        return (
            "ceramic" in description
            and (
                "dual in-line" in description
                or "dual-in-line" in description
                or "dip" in description
            )
        )

    if "small outline" in query or "soic" in query:
        return (
            "small outline" in description
            or "soic" in description
        )

    if "dip" in query:
        return (
            "dual in-line" in description
            or "dual-in-line" in description
            or "dip" in description
        )

    return None


# ============================================================
# DOCUMENT REGISTRY
# ============================================================

def load_registered_documents():
    documents = list_documents()

    if isinstance(documents, dict):
        documents = documents.get("documents", [])

    return [
        document
        for document in documents
        if document.get("status") == "ready"
    ]


# ============================================================
# LOAD PROCESSED DOCUMENT
# ============================================================

def load_processed_document(document):
    processed_path = document.get("processed_path")

    if processed_path:
        path = Path(processed_path)
    else:
        document_id = document.get("document_id")
        path = PROCESSED_DIR / f"{document_id}.json"

    if not path.exists():
        return {}

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


# ============================================================
# LOAD REGISTERED VECTOR STORES
# ============================================================

def load_all_vector_stores():
    registered_documents = load_registered_documents()

    if not registered_documents:
        raise FileNotFoundError(
            "No registered documents with ready status were found."
        )

    stores = []

    for document in registered_documents:
        document_id = document.get("document_id")

        if not document_id:
            continue

        vector_store_path = document.get("vector_store_path")

        if vector_store_path:
            store_dir = Path(vector_store_path)
        else:
            store_dir = VECTOR_STORE_DIR / document_id

        index_path = store_dir / "index.faiss"
        metadata_path = store_dir / "metadata.json"

        if not index_path.exists() or not metadata_path.exists():
            print(
                f"Skipping {document_id}: "
                "vector index or metadata is missing."
            )
            continue

        index = faiss.read_index(str(index_path))

        with open(metadata_path, "r", encoding="utf-8") as file:
            metadata = json.load(file)

        chunks = metadata.get("chunks", [])

        if index.ntotal != len(chunks):
            raise ValueError(
                f"Index and metadata mismatch for {document_id}: "
                f"{index.ntotal} vectors, {len(chunks)} chunks."
            )

        if index.ntotal == 0:
            continue

        metadata_document_id = metadata.get("document_id")

        if (
            metadata_document_id
            and metadata_document_id != document_id
        ):
            raise ValueError(
                f"Document ID mismatch in vector store: {store_dir}"
            )

        processed_document = load_processed_document(document)

        family_identifiers = extract_family_identifiers(
            processed_document
        )

        stores.append({
            "document_id": document_id,
            "document_name": document.get(
                "original_filename",
                metadata.get(
                    "original_filename",
                    metadata.get("document_name", document_id),
                ),
            ),
            "index": index,
            "chunks": chunks,
            "family_identifiers": family_identifiers,
            "document": processed_document,
        })

    if not stores:
        raise FileNotFoundError(
            "No valid registered vector stores could be loaded."
        )

    return stores


# ============================================================
# QUERY EMBEDDING
# ============================================================

def generate_query_embedding(query):
    response = ollama.embeddings(
        model=EMBEDDING_MODEL,
        prompt=f"search_query: {query}",
    )

    embedding = np.asarray(
        response["embedding"],
        dtype=np.float32,
    ).reshape(1, -1)

    if not np.isfinite(embedding).all():
        raise ValueError(
            "Query embedding contains invalid values."
        )

    faiss.normalize_L2(embedding)

    return embedding


# ============================================================
# CHUNK TEXT
# ============================================================

def get_chunk_text(chunk):
    content = chunk.get("content", "")

    if isinstance(content, dict):
        content = json.dumps(
            content,
            ensure_ascii=False,
        )

    metadata = chunk.get("metadata", {})
    values = metadata.get("values", {})

    if values:
        return (
            f"{content} "
            f"{json.dumps(values, ensure_ascii=False)}"
        )

    return str(content)


# ============================================================
# TECHNICAL SPECIFICATION MATCHING
# ============================================================

SPECIFICATION_PATTERNS = {
    "clock_frequency": [
        r"\bclock frequency\b",
        r"\bclock rate\b",
        r"\bmaximum clock\b",
        r"\bmax(?:imum)? operating frequency\b",
        r"\bfclk\b",
    ],

    "bandwidth": [
        r"\bbandwidth\b",
        r"\bunity gain bandwidth\b",
        r"\bgain bandwidth product\b",
        r"\bgbw\b",
        r"\bunity gain crossover frequency\b",
    ],

    "supply_voltage": [
        r"\bsupply voltage\b",
        r"\bvcc\b",
        r"\bvdd\b",
        r"\bpower supply voltage\b",
    ],

    "operating_temperature": [
        r"\boperating temperature\b",
        r"\bambient temperature\b",
        r"\boperating ambient\b",
    ],

    "power_dissipation": [
        r"\bpower dissipation\b",
        r"\bmaximum power\b",
    ],

    "slew_rate": [
        r"\bslew rate\b",
        r"\bvoltage slew rate\b",
    ],

    "input_offset_voltage": [
        r"\binput offset voltage\b",
        r"\boffset voltage\b",
    ],

    "input_bias_current": [
        r"\binput bias current\b",
        r"\bbias current\b",
        r"\binput current\b",
        r"\bibias\b",
    ],

    "output_current": [
        r"\boutput current\b",
        r"\bmaximum output current\b",
    ],
}


def normalize_specification_text(text):
    normalized = str(text).lower()

    normalized = re.sub(
        r"[-_/]+",
        " ",
        normalized,
    )

    return normalized


def detect_specification_concept(query):
    normalized = normalize_specification_text(query)

    for concept, patterns in SPECIFICATION_PATTERNS.items():
        if any(
            re.search(pattern, normalized)
            for pattern in patterns
        ):
            return concept

    return None


def chunk_matches_specification(chunk, concept):
    patterns = SPECIFICATION_PATTERNS.get(concept)

    if not patterns:
        return True

    content = normalize_specification_text(
        get_chunk_text(chunk)
    )

    return any(
        re.search(pattern, content)
        for pattern in patterns
    )


def filter_by_specification_concept(results, query):
    concept = detect_specification_concept(query)

    if concept is None:
        return results

    filtered = []

    for result in results:
        chunk = result.get("chunk", result)

        if chunk_matches_specification(
            chunk,
            concept,
        ):
            filtered.append(result)

    return filtered


# ============================================================
# EXACT PART NUMBER DETECTION
# ============================================================

def get_exact_part_match(query, store):
    family_identifiers = store.get(
        "family_identifiers",
        [],
    )

    return extract_part_number(
        query,
        family_identifiers,
    )


# ============================================================
# DEVICE VARIANT MATCHING
# ============================================================

def chunk_matches_requested_variant(chunk, part_number):
    """
    Determine whether a chunk belongs to the requested device.

    Handles:
        TL08xH -> TL081H, TL082H, etc.
        TL08xC -> TL081C, TL082C, etc.
        TL081M -> TL081M only.

    A package-only row inherits its table section's device scope.
    """

    if not part_number:
        return True

    metadata = chunk.get("metadata", {})
    values = metadata.get("values", {})

    requested = re.sub(
        r"[^A-Z0-9]",
        "",
        str(part_number).upper(),
    )

    row_variant = str(
        values.get("DEVICE VARIANT", "")
        or metadata.get("variant", "")
    ).upper()

    section = str(
        metadata.get("table_section", "")
        or metadata.get("section", "")
    ).upper()

    device_pattern = r"\b[A-Z]{1,10}\d[A-Z0-9]*\b"

    row_devices = re.findall(
        device_pattern,
        row_variant,
    )

    if row_devices:
        scope = row_variant
    else:
        scope = section.split(":", 1)[-1]

    scope_devices = re.findall(
        device_pattern,
        scope,
    )

    if not scope_devices:
        return True

    for device in scope_devices:
        pattern = re.escape(device)

        # x is a digit wildcard only in device-family notation.
        pattern = re.sub(
            r"(?<=\d)X(?=[A-Z])",
            r"[0-9]",
            pattern,
        )

        if re.fullmatch(pattern, requested):
            return True

    return False


# ============================================================
# EXACT PART MATCHING
# ============================================================

def chunk_matches_exact_part(
    chunk,
    part_number,
    family_identifiers,
):
    metadata = chunk.get("metadata", {})
    values = metadata.get("values", {})

    if not chunk_matches_requested_variant(
        chunk,
        part_number,
    ):
        return False

    possible_values = [
        chunk.get("content", ""),
        values.get("DESCRIPTION", ""),
        values.get("ORDER CODE", ""),
        values.get("DEVICE", ""),
        values.get("PART NUMBER", ""),
    ]

    for value in possible_values:
        if not value:
            continue

        if matches_exact_part(
            str(value),
            part_number,
            family_identifiers,
        ):
            return True

    return False


# ============================================================
# BM25 INDEX
# ============================================================

def build_bm25_index(chunks):
    searchable_chunks = []
    tokenized_chunks = []

    excluded_types = {
        "visual_reference",
        "pinout_candidate",
    }

    for chunk in chunks:
        if chunk.get("chunk_type") in excluded_types:
            continue

        text = get_chunk_text(chunk)
        tokens = tokenize(text)

        if not tokens:
            continue

        searchable_chunks.append(chunk)
        tokenized_chunks.append(tokens)

    if not tokenized_chunks:
        return None, []

    return (
        BM25Okapi(tokenized_chunks),
        searchable_chunks,
    )


# ============================================================
# PINOUT CANDIDATE RETRIEVAL
# ============================================================

def retrieve_pinout_candidates(all_chunks):
    results = []

    for chunk in all_chunks:
        if chunk.get("chunk_type") != "pinout_candidate":
            continue

        metadata = chunk.get("metadata", {})

        verification = metadata.get(
            "verification",
            "not_verified",
        )

        results.append({
            "document_id": chunk.get("document_id"),
            "document": chunk.get("document"),
            "chunk": chunk,
            "score": 0.0,
            "fusion_score": 0.0,
            "ranking_score": 0.0,
            "exact_part_match": False,
            "package_match": None,
            "verification": verification,
            "is_verified": verification == "verified",
        })

    return results


# ============================================================
# TABLE GROUP EXPANSION
# ============================================================

def expand_table_records(
    results,
    all_chunks,
    max_tables=3,
    part_numbers_by_document=None,
):
    if part_numbers_by_document is None:
        part_numbers_by_document = {}

    selected_tables = {}

    for result in results:
        chunk = result["chunk"]

        if chunk.get("chunk_type") != "table_record":
            continue

        metadata = chunk.get("metadata", {})
        table_index = metadata.get("table_index")
        page_number = chunk.get("page_number")

        if table_index is None or page_number is None:
            continue

        key = (
            result["document_id"],
            page_number,
            table_index,
        )

        if key not in selected_tables:
            selected_tables[key] = result

        if len(selected_tables) >= max_tables:
            break

    expanded_results = list(results)

    existing_ids = {
        result["chunk"].get("chunk_id")
        for result in expanded_results
    }

    for (
        document_id,
        page_number,
        table_index,
    ), parent in selected_tables.items():

        part_number = part_numbers_by_document.get(
            document_id
        )

        for candidate in all_chunks:

            if candidate.get("document_id") != document_id:
                continue

            if candidate.get("chunk_type") != "table_record":
                continue

            metadata = candidate.get("metadata", {})

            if candidate.get("page_number") != page_number:
                continue

            if metadata.get("table_index") != table_index:
                continue

            if not chunk_matches_requested_variant(
                candidate,
                part_number,
            ):
                continue

            chunk_id = candidate.get("chunk_id")

            if not chunk_id or chunk_id in existing_ids:
                continue

            expanded_results.append({
                "document_id": document_id,
                "document": candidate.get(
                    "document",
                    parent.get("document", document_id),
                ),
                "chunk": candidate,
                "score": parent.get("score", 0.0),
                "dense_score": parent.get("dense_score"),
                "dense_rank": parent.get("dense_rank"),
                "bm25_score": parent.get("bm25_score"),
                "bm25_rank": parent.get("bm25_rank"),
                "fusion_score": parent.get(
                    "fusion_score",
                    0.0,
                ),
                "ranking_score": parent.get(
                    "ranking_score",
                    0.0,
                ),
                "exact_part_match": parent.get(
                    "exact_part_match",
                    False,
                ),
                "package_match": parent.get("package_match"),
                "expanded_from_table": True,
            })

            existing_ids.add(chunk_id)

    expanded_results.sort(
        key=lambda item: item.get(
            "ranking_score",
            0.0,
        ),
        reverse=True,
    )

    return expanded_results


# ============================================================
# HYBRID RETRIEVAL
# ============================================================

def retrieve_hybrid(
    query,
    top_k=8,
    expand_tables=True,
):
    """
    Hybrid retrieval using FAISS and BM25 with RRF.

    expand_tables=True:
        Expand selected table groups while respecting device variants.

    expand_tables=False:
        Return independently retrieved chunks.
    """

    query = str(query).strip()

    if not query:
        return []

    stores = load_all_vector_stores()

    # --------------------------------------------------------
    # STRICT DOCUMENT ISOLATION
    # --------------------------------------------------------

    matched_stores = []

    for store in stores:
        part_number = extract_part_number(
            query,
            store["family_identifiers"],
        )

        if part_number:
            matched_stores.append(store)

    if len(matched_stores) == 1:
        stores = matched_stores

    elif len(matched_stores) > 1:
        print(
            "AMBIGUOUS: Multiple datasheets match this part number."
        )
        return []

    else:
        if len(stores) > 1:
            print(
                "NO MATCHING DATASHEET: "
                "Specify a supported IC part number."
            )
            return []

    all_results = []
    all_chunks = []
    part_numbers_by_document = {}

    # --------------------------------------------------------
    # COLLECT CHUNKS
    # --------------------------------------------------------

    for store in stores:
        document_id = store["document_id"]
        document_name = store["document_name"]

        for chunk in store["chunks"]:
            chunk_copy = dict(chunk)
            chunk_copy["document_id"] = document_id
            chunk_copy["document"] = document_name

            all_chunks.append(chunk_copy)

    # --------------------------------------------------------
    # PINOUT QUESTIONS
    # --------------------------------------------------------

    if is_pinout_query(query):
        return retrieve_pinout_candidates(all_chunks)

    # --------------------------------------------------------
    # QUERY EMBEDDING
    # --------------------------------------------------------

    query_embedding = generate_query_embedding(query)

    # --------------------------------------------------------
    # RETRIEVE FROM EACH DOCUMENT
    # --------------------------------------------------------

    for store in stores:
        document_id = store["document_id"]
        document_name = store["document_name"]
        index = store["index"]
        chunks = store["chunks"]

        family_identifiers = store["family_identifiers"]

        print(
            f"{document_id} -> {index.ntotal} vectors"
        )

        part_number = extract_part_number(
            query,
            family_identifiers,
        )

        part_numbers_by_document[document_id] = part_number

        # ----------------------------------------------------
        # DENSE RETRIEVAL
        # ----------------------------------------------------

        if query_embedding.shape[1] != index.d:
            raise ValueError(
                f"Embedding dimension mismatch for {document_name}: "
                f"query={query_embedding.shape[1]}, index={index.d}"
            )

        dense_scores, dense_indices = index.search(
            query_embedding,
            min(DENSE_CANDIDATES, index.ntotal),
        )

        dense_rank = {}

        for rank, (score, chunk_index) in enumerate(
            zip(dense_scores[0], dense_indices[0]),
            start=1,
        ):
            if chunk_index < 0 or chunk_index >= len(chunks):
                continue

            chunk = chunks[int(chunk_index)]

            if chunk.get("chunk_type") in {
                "pinout_candidate",
                "visual_reference",
            }:
                continue

            dense_rank[int(chunk_index)] = {
                "rank": rank,
                "score": float(score),
            }

        # ----------------------------------------------------
        # BM25 RETRIEVAL
        # ----------------------------------------------------

        bm25, searchable_chunks = build_bm25_index(chunks)

        bm25_rank = {}
        bm25_scores_by_id = {}

        if bm25 is not None:
            scores = bm25.get_scores(
                tokenize(query)
            )

            ranked_indices = np.argsort(scores)[::-1][
                :BM25_CANDIDATES
            ]

            for rank, index_value in enumerate(
                ranked_indices,
                start=1,
            ):
                score = float(scores[index_value])

                if score <= 0:
                    continue

                chunk = searchable_chunks[
                    int(index_value)
                ]

                chunk_id = chunk.get("chunk_id")

                if not chunk_id:
                    continue

                bm25_rank[chunk_id] = rank
                bm25_scores_by_id[chunk_id] = score

        # ----------------------------------------------------
        # RECIPROCAL RANK FUSION
        # ----------------------------------------------------

        candidates = {}

        for chunk_index, dense_info in dense_rank.items():
            chunk = chunks[chunk_index]
            chunk_id = chunk.get("chunk_id")

            if not chunk_id:
                continue

            candidates[chunk_id] = {
                "chunk": chunk,
                "dense_score": dense_info["score"],
                "dense_rank": dense_info["rank"],
                "bm25_score": 0.0,
                "bm25_rank": None,
                "fusion_score": (
                    1.0 / (
                        RRF_K + dense_info["rank"]
                    )
                ),
            }

        for chunk in searchable_chunks:
            chunk_id = chunk.get("chunk_id")

            if chunk_id not in bm25_rank:
                continue

            rank = bm25_rank[chunk_id]

            if chunk_id not in candidates:
                candidates[chunk_id] = {
                    "chunk": chunk,
                    "dense_score": None,
                    "dense_rank": None,
                    "bm25_score": bm25_scores_by_id.get(
                        chunk_id,
                        0.0,
                    ),
                    "bm25_rank": rank,
                    "fusion_score": 0.0,
                }

            candidates[chunk_id]["bm25_score"] = (
                bm25_scores_by_id.get(
                    chunk_id,
                    0.0,
                )
            )

            candidates[chunk_id]["bm25_rank"] = rank

            candidates[chunk_id]["fusion_score"] += (
                1.0 / (RRF_K + rank)
            )

        # ----------------------------------------------------
        # EXACT PART AND PACKAGE RELEVANCE
        # ----------------------------------------------------

        package_required = package_matches("", query)

        for candidate in candidates.values():
            chunk = candidate["chunk"]

            # Reject chunks belonging to other variants.
            if part_number and not chunk_matches_requested_variant(
                chunk,
                part_number,
            ):
                continue

            exact_match = False

            if part_number:
                exact_match = chunk_matches_exact_part(
                    chunk,
                    part_number,
                    family_identifiers,
                )

            text = get_chunk_text(chunk)

            package_match = None

            if package_required is not None:
                package_match = package_matches(
                    text,
                    query,
                )

            candidate["exact_part_match"] = exact_match
            candidate["package_match"] = package_match

            candidate["document_id"] = document_id
            candidate["document"] = document_name

            candidate["score"] = candidate["fusion_score"]

            candidate["ranking_score"] = (
                candidate["fusion_score"]
                + (0.05 if exact_match else 0.0)
                + (
                    0.02
                    if package_match is True
                    else 0.0
                )
            )

            all_results.append(candidate)

    # ========================================================
    # GLOBAL RANKING
    # ========================================================

    all_results.sort(
        key=lambda item: item["ranking_score"],
        reverse=True,
    )

    # --------------------------------------------------------
    # FILTER BY SPECIFICATION CONCEPT
    # --------------------------------------------------------

    all_results = filter_by_specification_concept(
        all_results,
        query,
    )

    selected = all_results[:top_k]

    # --------------------------------------------------------
    # OPTIONAL TABLE EXPANSION
    # --------------------------------------------------------

    if expand_tables:
        selected = expand_table_records(
            selected,
            all_chunks,
            part_numbers_by_document=part_numbers_by_document,
        )

    selected.sort(
        key=lambda item: item.get(
            "ranking_score",
            0.0,
        ),
        reverse=True,
    )

    return selected


# ============================================================
# MANUAL TEST
# ============================================================

if __name__ == "__main__":
    question = (
        "What is the input bias current of TL081?"
    )

    print("\nQUERY:", question)

    stores = load_all_vector_stores()

    print("\nDOCUMENTS LOADED:", len(stores))

    for store in stores:
        print(
            store["document_id"],
            "->",
            store["index"].ntotal,
            "vectors",
        )

    results = retrieve_hybrid(
        question,
        top_k=8,
        expand_tables=False,
    )

    print("\nRETRIEVED CHUNKS:", len(results))

    for result in results:
        chunk = result["chunk"]

        print("\n" + "=" * 60)
        print("DOCUMENT:", result["document"])
        print("CHUNK ID:", chunk.get("chunk_id"))
        print("TYPE:", chunk.get("chunk_type"))
        print("PAGE:", chunk.get("page_number"))
        print("SECTION:", chunk.get("metadata", {}).get("table_section"))
        print("VARIANT:", chunk.get("metadata", {}).get("variant"))
        print("EXACT PART MATCH:", result.get("exact_part_match"))
        print("SCORE:", result.get("score"))
        print("CONTENT:")
        print(get_chunk_text(chunk))


import ollama
import faiss
import numpy as np

# ==========================================
# 1. SAMPLE TECHNICAL DOCUMENTS
# ==========================================

documents = [
    "TIM1_CR1 is the timer control register used to configure timer operation.",
    "GPIO pins support digital input and output operations.",
    "UART is a serial communication protocol.",
    "The ADC converts analog signals into digital values.",
    "The timer counter can be enabled through the CEN bit."
]

# Keep the original text separately.
# FAISS stores vectors, not these documents.
metadata = documents.copy()


# ==========================================
# 2. GENERATE DOCUMENT EMBEDDINGS
# ==========================================

print("\nGenerating document embeddings...")

response = ollama.embed(
    model="nomic-embed-text",
    input=[
        "search_document: " + doc
        for doc in documents
    ]
)

embeddings = np.array(
    response["embeddings"],
    dtype=np.float32
)

print("Embedding shape:", embeddings.shape)
print("Vector dimensions:", embeddings.shape[1])


# ==========================================
# 3. NORMALIZE VECTORS
# ==========================================

faiss.normalize_L2(embeddings)


# ==========================================
# 4. CREATE FAISS INDEX
# ==========================================

dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)

index.add(embeddings)

print("\nFAISS index created!")
print("Total vectors stored:", index.ntotal)


# ==========================================
# 5. USER QUERY
# ==========================================

query = "Which register enables the timer counter?"

print("\nUser query:", query)


# ==========================================
# 6. GENERATE QUERY EMBEDDING
# ==========================================

query_response = ollama.embed(
    model="nomic-embed-text",
    input="search_query: " + query
)

query_vector = np.array(
    query_response["embeddings"],
    dtype=np.float32
)

faiss.normalize_L2(query_vector)


# ==========================================
# 7. SEARCH USING FAISS
# ==========================================

scores, indices = index.search(
    query_vector,
    k=3
)


# ==========================================
# 8. DISPLAY RESULTS
# ==========================================

print("\nMOST RELEVANT DOCUMENTS")

for rank, (score, idx) in enumerate(
    zip(scores[0], indices[0]), start=1
):

    if idx == -1:
        continue

    print(f"\nRank: {rank}")
    print(f"Similarity: {score:.4f}")
    print(f"Document: {metadata[idx]}")


print("\nFAISS + NOMIC TEST COMPLETED!")

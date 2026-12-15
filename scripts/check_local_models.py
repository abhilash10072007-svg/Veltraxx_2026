
import ollama

# ==================================
# TEST 1: QWEN3.5-4B
# ==================================

print("\nTesting Qwen3.5-4B...")

response = ollama.chat(
    model="qwen3.5:4b",
    messages=[
        {
            "role": "user",
            "content": "Explain what a microcontroller is in 3 sentences."
        }
    ]
)

print("\nQWEN RESPONSE:")
print(response.message.content)


# ==================================
# TEST 2: NOMiC EMBEDDING MODEL
# ==================================

print("\nTesting Nomic Embedding Model...")

embedding_response = ollama.embed(
    model="nomic-embed-text",
    input="TIM1_CR1 is a timer control register."
)

vector = embedding_response.embeddings[0]

print("\nEMBEDDING TEST:")
print("Vector dimensions:", len(vector))
print("First 5 values:", vector[:5])


# ==================================
# FINAL STATUS
# ==================================

print("\nBoth local models tested successfully!")

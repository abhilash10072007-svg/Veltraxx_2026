
from ingestion.answer_generator import generate_answer


def main():
    print("=" * 60)
    print("          VELTRAXX OFFLINE RAG ASSISTANT")
    print("=" * 60)

    while True:
        question = input(
            "\nAsk your datasheet question (or type 'exit'): "
        ).strip()

        if question.lower() == "exit":
            print("Exiting Veltraxx. Goodbye!")
            break

        if not question:
            print("Please enter a question.")
            continue

        try:
            print("\nSearching datasheet and generating answer...")
            result = generate_answer(question)

            print("\n" + "=" * 60)
            print("ANSWER")
            print("=" * 60)
            print(result["answer"])

            print("\n" + "=" * 60)
            print("SOURCES")
            print("=" * 60)

            for source in result["sources"]:
                print(f"Document: {source['document']}")
                print(f"Page: {source['page']}")
                print(f"Section: {source['section']}")
                print(f"Chunk ID: {source['chunk_id']}")
                print(f"Similarity: {source['similarity']}")
                print("-" * 40)

            if not result["sources"]:
                print("No supporting sources found.")

        except Exception as error:
            print(f"\nERROR: {error}")


if __name__ == "__main__":
    main()

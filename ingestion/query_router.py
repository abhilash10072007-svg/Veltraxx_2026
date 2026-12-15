
from ingestion.exact_lookup import exact_lookup, extract_part_number
from ingestion.hybrid_retriever import retrieve_hybrid
from ingestion.answer_generator import generate_answer


def is_exact_lookup_query(question):
    """
    Identify questions that can be answered directly
    from structured datasheet records.
    """
    keywords = [
        "order code",
        "part number",
        "package",
        "temperature range",
        "drawing number",
        "dwg",
        "pin count"
    ]

    question_lower = question.lower()

    return (
        extract_part_number(question) is not None
        and any(keyword in question_lower for keyword in keywords)
    )


def route_query(question):
    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    # PATH 1: Deterministic exact lookup
    if is_exact_lookup_query(question):
        result = exact_lookup(question)

        return {
            "route": "exact_lookup",
            "question": question,
            "answer": result,
            "used_llm": False
        }

    # PATH 2: Hybrid retrieval + LLM reasoning
    retrieved = retrieve_hybrid(question, top_k=8)

    if not retrieved:
        return {
            "route": "not_found",
            "question": question,
            "answer": "NOT FOUND IN PROVIDED DATASHEET",
            "sources": [],
            "used_llm": False
        }

    # PATH 3: LLM reasoning using retrieved evidence
    result = generate_answer(question, retrieved_chunks=retrieved)

    return {
        "route": "llm_reasoning",
        "question": question,
        "answer": result["answer"],
        "sources": result["sources"],
        "used_llm": True
    }


if __name__ == "__main__":
    print("=" * 60)
    print("        VELTRAXX OFFLINE QUERY ROUTER")
    print("=" * 60)

    while True:
        question = input(
            "\nAsk a datasheet question (or type 'exit'): "
        ).strip()

        if question.lower() == "exit":
            print("Exiting Veltraxx.")
            break

        try:
            result = route_query(question)

            print("\nROUTE:", result["route"])
            print("USED LLM:", result["used_llm"])
            print("\nANSWER:")
            print(result["answer"])

            if result.get("sources"):
                print("\nSOURCES:")
                for source in result["sources"]:
                    print(source)

        except Exception as error:
            print("\nERROR:", error)

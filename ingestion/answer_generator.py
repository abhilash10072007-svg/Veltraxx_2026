import re
import json
import ollama

from pathlib import Path

from ingestion.hybrid_retriever import retrieve_hybrid

from ingestion.exact_lookup import (
    load_registered_documents,
    extract_family_identifiers,
    extract_part_number,
)

from ingestion.document_registry import list_documents

LLM_MODEL = "qwen3.5:4b"

MAX_GENERAL_SOURCES = 8

NOT_FOUND = "NOT FOUND IN PROVIDED DATASHEET"


# ============================================================
# 1. QUESTION INTENT
# ============================================================

def detect_question_intent(query: str) -> str:

    query = query.lower()

    if any(term in query for term in [
        "absolute maximum",
        "maximum ratings",
        "absolute ratings",
    ]):
        return "absolute_maximum_ratings"

    if any(term in query for term in [
        "operating temperature",
        "ambient temperature",
    ]):
        return "operating_temperature"

    if "power dissipation" in query:
        return "power_dissipation"

    if any(term in query for term in [
        "input bias current",
        "bias current",
        "ibias",
    ]):
        return "input_bias_current"

    if any(term in query for term in [
        "input offset voltage",
        "offset voltage",
    ]) or re.search(r"\bvos\b", query):
        return "input_offset_voltage"

    pinout_terms = [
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

    if any(term in query for term in pinout_terms):
        return "pinout"

    if re.search(r"\bpin\s*[-#]?\s*\d+\b", query):
        return "pinout"

    if "equivalent circuit" in query:
        return "equivalent_circuit"

    return "general"


# ============================================================
# 2. RESULT NORMALIZATION
# ============================================================

def get_chunk(result: dict) -> dict:

    chunk = result.get("chunk")

    if isinstance(chunk, dict):
        return chunk

    return result


def get_source_field(
    result,
    chunk,
    field,
    default="Unknown",
):

    aliases = {
        "document": [
            "document",
            "document_name",
            "original_filename",
        ],
        "page": [
            "page",
            "page_number",
        ],
        "section": [
            "section",
        ],
        "chunk_id": [
            "chunk_id",
        ],
        "chunk_type": [
            "chunk_type",
        ],
    }

    for key in aliases.get(field, [field]):

        value = result.get(key)

        if value is None:
            value = chunk.get(key)

        if value is not None:
            return value

    return default


def get_content_text(chunk):

    content = chunk.get("content", "")

    if isinstance(content, dict):
        return json.dumps(
            content,
            ensure_ascii=False,
        )

    return str(content)


def normalize_text(value):

    value = str(value or "").lower()

    value = re.sub(r"\s+", " ", value)

    return value.strip()


def normalize_parameter(value):

    value = normalize_text(value)

    value = re.sub(r"[-_/]+", " ", value)

    value = re.sub(r"\s+", " ", value)

    return value.strip()


# ============================================================
# 3. TABLE RECORD EXTRACTION
# ============================================================

def get_table_values(result):

    chunk = get_chunk(result)

    if chunk.get("chunk_type") != "table_record":
        return None

    metadata = chunk.get("metadata", {})

    values = metadata.get("values")

    if not isinstance(values, dict):
        return None

    return values


def get_parameter_name(values):

    return (
        values.get("PARAMETER_NAME")
        or values.get("PARAMETER")
        or ""
    )


def get_record_description(values):

    fields = [
        get_parameter_name(values),
        values.get("SYMBOL", ""),
        values.get("CONDITIONS", ""),
        values.get("TEST CONDITIONS", ""),
    ]

    return normalize_parameter(
        " ".join(
            str(field)
            for field in fields
            if field
        )
    )


def get_rating_text(values):

    rating = str(
        values.get("RATING", "")
    ).strip()

    unit = str(
        values.get("UNIT", "")
    ).strip()

    if rating and unit:
        return f"{rating} {unit}"

    return rating or unit or "Not specified"


# ============================================================
# 4. SECTION FILTERING
# ============================================================

def get_result_section(result):

    chunk = get_chunk(result)

    return normalize_parameter(
        get_source_field(
            result,
            chunk,
            "section",
            default="",
        )
    )


def is_absolute_maximum_section(result):

    section = get_result_section(result)

    return "absolute maximum ratings" in section


def is_operating_temperature_section(result):

    section = get_result_section(result)

    return (
        "absolute maximum ratings" in section
        or "recommended operating conditions" in section
        or "operating conditions" in section
    )


def is_power_dissipation_section(result):

    section = get_result_section(result)

    return (
        "absolute maximum ratings" in section
        or "power dissipation" in section
    )


# ============================================================
# 5. QUESTION-SPECIFIC TABLE FILTERING
# ============================================================

def matches_absolute_maximum_parameter(values, query):

    parameter = get_record_description(values)

    query = normalize_parameter(query)

    if "differential" in query and "input" in query:
        return "differential input voltage" in parameter

    if "supply voltage" in query:
        return "supply voltage" in parameter

    if "input voltage" in query:
        return (
            "input voltage" in parameter
            and "differential" not in parameter
        )

    if "input current" in query:
        return "input current" in parameter

    if "storage temperature" in query:
        return "storage temperature" in parameter

    if "lead soldering" in query:
        return "lead soldering temperature" in parameter

    if "short circuit" in query:
        return (
            "output short circuit" in parameter
            and "short circuit current" not in parameter
        )

    if "power dissipation" in query:
        return "power dissipation" in parameter

    if (
        "operating temperature" in query
        or "ambient temperature" in query
    ):
        return "operating ambient temperature" in parameter

    return (
        "all absolute maximum" in query
        or "absolute maximum ratings table" in query
        or "complete absolute maximum ratings" in query
    )


def select_absolute_maximum_records(results, query):

    selected = []
    seen = set()

    for result in results:

        values = get_table_values(result)

        if values is None:
            continue

        if not is_absolute_maximum_section(result):
            continue

        if not matches_absolute_maximum_parameter(
            values,
            query,
        ):
            continue

        chunk = get_chunk(result)

        key = (
            get_source_field(result, chunk, "document"),
            get_source_field(result, chunk, "page"),
            get_source_field(result, chunk, "chunk_id"),
        )

        if key in seen:
            continue

        seen.add(key)

        selected.append(result)

    return selected


def select_operating_temperature_records(results, query):

    selected = []
    seen = set()

    family_identifiers = []

    for document in load_registered_documents():

        for identifier in extract_family_identifiers(document):

            if identifier not in family_identifiers:
                family_identifiers.append(identifier)

    requested_part = extract_part_number(
        query,
        family_identifiers,
    )

    for result in results:

        values = get_table_values(result)

        if values is None:
            continue

        if not is_operating_temperature_section(result):
            continue

        parameter = normalize_parameter(
            get_parameter_name(values)
        )

        if "operating ambient temperature" not in parameter:
            continue

        if requested_part:

            variant = str(
                values.get("DEVICE_VARIANT", "")
            ).upper().strip()

            if not variant:
                continue

            pattern = (
                r"(?<![A-Z0-9])"
                + re.escape(requested_part)
                + r"(?![A-Z0-9])"
            )

            if not re.search(pattern, variant):
                continue

        chunk = get_chunk(result)

        key = (
            get_source_field(result, chunk, "document"),
            get_source_field(result, chunk, "page"),
            get_source_field(result, chunk, "chunk_id"),
        )

        if key in seen:
            continue

        seen.add(key)

        selected.append(result)

    return selected


def select_power_dissipation_records(results):

    selected = []
    seen = set()

    for result in results:

        values = get_table_values(result)

        if values is None:
            continue

        if not is_power_dissipation_section(result):
            continue

        parameter = normalize_parameter(
            get_parameter_name(values)
        )

        if "power dissipation" not in parameter:
            continue

        chunk = get_chunk(result)

        key = (
            get_source_field(result, chunk, "document"),
            get_source_field(result, chunk, "page"),
            get_source_field(result, chunk, "chunk_id"),
        )

        if key in seen:
            continue

        seen.add(key)

        selected.append(result)

    return selected


# ============================================================
# 6. DEVICE-SPECIFIC TABLE LOOKUP
# ============================================================

def get_device_column_groups(values):
    """
    Extract device-specific column groups.

    Examples:
        LM324/SA534/LM2902 Typ
        LM324A Max
    """

    groups = []

    for key in values:

        match = re.match(
            r"^(.*?)\s+(MIN|TYP|MAX)$",
            str(key).strip(),
            re.IGNORECASE,
        )

        if not match:
            continue

        group = match.group(1).strip()

        if group and group not in groups:
            groups.append(group)

    return groups


def get_matching_device_groups(values, requested_part):
    """
    Match a requested part against exact device identifiers.

    LM324 must not match LM324A.
    """

    groups = get_device_column_groups(values)

    if not requested_part:
        return groups

    requested_part = requested_part.upper().strip()

    matching = []

    for group in groups:

        variants = [
            item.strip().upper()
            for item in group.split("/")
        ]

        if requested_part in variants:
            matching.append(group)

    return matching


def get_requested_part(query):

    family_identifiers = []

    for document in load_registered_documents():

        for identifier in extract_family_identifiers(document):

            if identifier not in family_identifiers:
                family_identifiers.append(identifier)

    return extract_part_number(
        query,
        family_identifiers,
    )


def get_specification_symbol(values):

    return re.sub(
        r"[^A-Z0-9]",
        "",
        str(values.get("SYMBOL", "")).upper(),
    )

def load_all_registered_table_records():
    """
    Load every table record from all successfully registered
    datasheets, independently of semantic retrieval.
    """

    results = []

    for document in list_documents():

        if document.get("status") != "ready":
            continue

        chunks_path = document.get("chunks_path")

        if not chunks_path:
            continue

        path = Path(chunks_path)

        if not path.is_file():
            continue

        try:
            with path.open("r", encoding="utf-8") as file:
                data = json.load(file)

        except (OSError, json.JSONDecodeError):
            continue

        chunks = data.get("chunks", [])

        for chunk in chunks:

            if chunk.get("chunk_type") != "table_record":
                continue

            chunk_copy = dict(chunk)

            chunk_copy["document_id"] = document["document_id"]
            chunk_copy["document"] = document.get(
                "original_filename",
                data.get("document_name", ""),
            )

            results.append({
                "chunk": chunk_copy,
                "document_id": document["document_id"],
                "document": chunk_copy["document"],
                "ranking_score": 1.0,
            })

    return results

def select_device_specification_records(
    results,
    query,
    expected_symbol,
    expected_parameter,
):
    """
    Generic deterministic selection for a device-specific
    datasheet specification.

    Only explicitly requested IC variants are accepted.
    """

    requested_part = get_requested_part(query)
    results = load_all_registered_table_records()

    if requested_part is None:
        return []

    selected = []
    seen = set()

    for result in results:

        values = get_table_values(result)

        if values is None:
            continue

        symbol = get_specification_symbol(values)

        parameter = normalize_parameter(
            get_parameter_name(values)
        )

        is_matching_specification = (
            symbol == expected_symbol
            or expected_parameter in parameter
        )

        if not is_matching_specification:
            continue

        matching_groups = get_matching_device_groups(
            values,
            requested_part,
        )

        if not matching_groups:
            continue

        chunk = get_chunk(result)

        key = (
            get_source_field(result, chunk, "document"),
            get_source_field(result, chunk, "page"),
            get_source_field(result, chunk, "chunk_id"),
        )

        if key in seen:
            continue

        seen.add(key)

        selected.append(result)

    return selected


def select_input_bias_current_records(results, query):

    return select_device_specification_records(
        results,
        query,
        expected_symbol="IBIAS",
        expected_parameter="input bias current",
    )


def select_input_offset_voltage_records(results, query):

    return select_device_specification_records(
        results,
        query,
        expected_symbol="VOS",
        expected_parameter="offset voltage",
    )


# ============================================================
# 7. SPECIFICATION FORMATTING
# ============================================================

def get_specification_unit(group, symbol, all_results):
    """
    Recover a missing unit from another record belonging
    to the same device group and specification symbol.
    """

    for result in all_results:

        values = get_table_values(result)

        if values is None:
            continue

        other_symbol = get_specification_symbol(values)

        if other_symbol != normalize_parameter(symbol).upper():
            continue

        if group not in get_device_column_groups(values):
            continue

        unit = str(
            values.get("UNIT", "")
        ).strip()

        if unit:
            return unit

    return ""


def format_device_specification_record(
    result,
    all_results,
    requested_part,
):
    """
    Format device-specific Min/Typ/Max values.

    Supports input bias current, input offset voltage
    and other compatible device-column specifications.
    """

    values = get_table_values(result)

    if values is None:
        return []

    symbol = str(
        values.get("SYMBOL", "")
    ).strip()

    groups = get_matching_device_groups(
        values,
        requested_part,
    )

    lines = []

    conditions = str(
        values.get("TEST CONDITIONS", "")
        or values.get("CONDITIONS", "")
    ).strip()

    for group in groups:

        typical = str(
            values.get(f"{group} Typ", "")
        ).strip()

        maximum = str(
            values.get(f"{group} Max", "")
        ).strip()

        minimum = str(
            values.get(f"{group} Min", "")
        ).strip()

        if not any([typical, maximum, minimum]):
            continue

        unit = str(
            values.get("UNIT", "")
        ).strip()

        if not unit:
            unit = get_specification_unit(
                group,
                symbol,
                all_results,
            )

        if "over temp" in conditions.lower():
            condition_label = "Over-temperature conditions"
        else:
            condition_label = "Standard conditions"

        lines.append(f"### {group}")
        lines.append(f"Condition: {condition_label}")

        if conditions:
            lines.append(f"Test conditions: {conditions}")

        if typical:
            lines.append(f"Typical: {typical} {unit}".strip())

        if maximum:
            lines.append(f"Maximum: {maximum} {unit}".strip())

        if minimum:
            lines.append(f"Minimum: {minimum} {unit}".strip())

        lines.append("")

    return lines


# ============================================================
# 8. DETERMINISTIC TABLE ANSWER GENERATION
# ============================================================

def format_table_record(result):

    values = get_table_values(result)

    if values is None:
        return None

    parameter = get_parameter_name(values)

    symbol = values.get("SYMBOL")

    rating = get_rating_text(values)

    package = values.get("PACKAGE")

    variant = values.get("DEVICE_VARIANT")

    conditions = (
        values.get("CONDITIONS")
        or values.get("TEST CONDITIONS")
    )

    lines = []

    if parameter:
        lines.append(f"Parameter: {parameter}")

    if symbol:
        lines.append(f"Symbol: {symbol}")

    lines.append(f"Rating: {rating}")

    if package:
        lines.append(f"Package: {package}")

    if variant:
        lines.append(f"Device variant: {variant}")

    if conditions:
        lines.append(f"Conditions: {conditions}")

    return "\n".join(lines)


def build_deterministic_table_answer(
    query,
    intent,
    results,
):

    if intent == "absolute_maximum_ratings":

        selected = select_absolute_maximum_records(
            results,
            query,
        )

        heading = "Absolute Maximum Ratings"

    elif intent == "operating_temperature":

        selected = select_operating_temperature_records(
            results,
            query,
        )

        heading = "Operating Temperature"

    elif intent == "power_dissipation":

        selected = select_power_dissipation_records(
            results,
        )

        heading = "Power Dissipation"

    elif intent == "input_bias_current":

        selected = select_input_bias_current_records(
            results,
            query,
        )

        heading = "Input Bias Current"

    elif intent == "input_offset_voltage":

        selected = select_input_offset_voltage_records(
            results,
            query,
        )

        heading = "Input Offset Voltage"

    else:
        return None

    if not selected:

        return {
            "question": query,
            "intent": intent,
            "answer": NOT_FOUND,
            "sources": [],
            "answer_method": "deterministic_table_lookup",
        }

    answer_lines = [
        f"## {heading}",
        "",
    ]

    if intent in {
        "input_bias_current",
        "input_offset_voltage",
    }:

        requested_part = get_requested_part(query)

        for result in selected:

            answer_lines.extend(
                format_device_specification_record(
                    result,
                    selected,
                    requested_part,
                )
            )

    else:

        record_number = 0

        for result in selected:

            record_text = format_table_record(result)

            if not record_text:
                continue

            record_number += 1

            answer_lines.append(
                f"### Record {record_number}"
            )

            answer_lines.append(record_text)

            answer_lines.append("")

    answer = "\n".join(answer_lines).strip()

    if not answer or answer == f"## {heading}":

        return {
            "question": query,
            "intent": intent,
            "answer": NOT_FOUND,
            "sources": [],
            "answer_method": "deterministic_table_lookup",
        }

    return {
        "question": query,
        "intent": intent,
        "answer": answer,
        "sources": prepare_sources(selected),
        "answer_method": "deterministic_table_lookup",
    }


# ============================================================
# 9. CONTEXT PREPARATION FOR GENERAL RAG
# ============================================================

def prepare_context(results: list) -> str:

    context_parts = []

    excluded_types = {
        "visual_reference",
        "pinout_candidate",
    }

    seen = set()

    for result in results:

        chunk = get_chunk(result)

        chunk_type = get_source_field(
            result,
            chunk,
            "chunk_type",
        )

        if chunk_type in excluded_types:
            continue

        document = get_source_field(
            result,
            chunk,
            "document",
        )

        page = get_source_field(
            result,
            chunk,
            "page",
        )

        section = get_source_field(
            result,
            chunk,
            "section",
        )

        chunk_id = get_source_field(
            result,
            chunk,
            "chunk_id",
        )

        key = (document, page, chunk_id)

        if key in seen:
            continue

        seen.add(key)

        content = get_content_text(chunk)

        if not content.strip():
            continue

        context_parts.append(
            f"""
CHUNK ID: {chunk_id}
DOCUMENT: {document}
PAGE: {page}
SECTION: {section}
CHUNK TYPE: {chunk_type}

EVIDENCE:
{content}
"""
        )

    return "\n--------------------\n".join(context_parts)


# ============================================================
# 10. PROMPT GENERATION
# ============================================================

def build_prompt(
    query: str,
    context: str,
    intent: str,
) -> str:

    intent_instructions = {

        "absolute_maximum_ratings": """
Use only evidence belonging to absolute maximum ratings.
Preserve exact values and conditions.
Do not reinterpret numerical values.
""",

        "operating_temperature": """
Identify the applicable device variant.
Do not combine temperature ranges belonging to different variants.
""",

        "power_dissipation": """
Include rating, unit, package and conditions.
Do not combine different package ratings.
""",

        "input_bias_current": """
Use only exact input-bias-current evidence.
Do not substitute another input-current specification.
""",

        "input_offset_voltage": """
Use only exact input-offset-voltage evidence.
Select VOS records, not IOS input-offset-current records.
Keep device variants and temperature conditions separate.
Preserve the exact signs and units.
""",

        "pinout": """
Do not infer pin functions.
If verified pin-number-to-function evidence is unavailable,
state PINOUT EXTRACTION NEEDS VERIFICATION.
""",

        "equivalent_circuit": """
Use only evidence from the supplied datasheet.
Do not claim to interpret a diagram from an image path alone.
""",

        "general": """
Answer only the specific question using relevant evidence.

A related specification is not necessarily an answer.
For example, unity-gain bandwidth is not a clock-frequency rating.

If the evidence does not explicitly state the requested
specification, return exactly:

NOT FOUND IN PROVIDED DATASHEET

Do not substitute related parameters for missing specifications.
""",
    }

    return f"""
You are Veltraxx, an offline electronics datasheet assistant.

Answer technical questions using ONLY the supplied evidence.

QUESTION INTENT:
{intent}

INTENT INSTRUCTIONS:
{intent_instructions[intent]}

STRICT EVIDENCE RULES:

1. Use only supplied evidence.
2. Never invent technical values or specifications.
3. Preserve exact symbols, part numbers, values and units.
4. Keep device variants separate.
5. Never combine unrelated table rows.
6. Include only information relevant to the question.
7. Preserve package names and operating conditions.
8. Do not calculate or reinterpret numerical values.
9. Never use external knowledge.
10. Do not assume similarly named devices are identical.
11. Cite supporting chunk IDs.
12. Include document name and page number.
13. A visual reference is not proof of diagram interpretation.
14. If evidence is insufficient, explain the limitation.
15. Do not treat a related specification as the requested specification.
16. If the requested information is absent, return exactly:

NOT FOUND IN PROVIDED DATASHEET

DATASHEET EVIDENCE:

{context}

USER QUESTION:

{query}

OUTPUT FORMAT:

## Answer
Give a direct answer.

## Supporting specifications
Include only relevant supporting specifications.

## Sources
List supporting chunk IDs, document names and page numbers.

Do not add unrelated information.
"""


# ============================================================
# 11. SOURCE METADATA
# ============================================================

def prepare_sources(results: list) -> list:

    sources = []

    seen = set()

    excluded_types = {
        "visual_reference",
        "pinout_candidate",
    }

    for result in results:

        chunk = get_chunk(result)

        chunk_type = get_source_field(
            result,
            chunk,
            "chunk_type",
        )

        if chunk_type in excluded_types:
            continue

        document = get_source_field(
            result,
            chunk,
            "document",
        )

        page = get_source_field(
            result,
            chunk,
            "page",
        )

        section = get_source_field(
            result,
            chunk,
            "section",
        )

        chunk_id = get_source_field(
            result,
            chunk,
            "chunk_id",
        )

        source_key = (
            document,
            page,
            chunk_id,
        )

        if source_key in seen:
            continue

        seen.add(source_key)

        sources.append({
            "document": document,
            "page": page,
            "section": section,
            "chunk_id": chunk_id,
        })

    return sources


# ============================================================
# 12. PINOUT SAFETY HANDLER
# ============================================================

def handle_pinout_question(query, results):

    candidates = []

    for result in results:

        chunk = get_chunk(result)

        if chunk.get("chunk_type") != "pinout_candidate":
            continue

        metadata = chunk.get("metadata", {})

        candidates.append({

            "document": get_source_field(
                result,
                chunk,
                "document",
            ),

            "page": get_source_field(
                result,
                chunk,
                "page",
            ),

            "chunk_id": get_source_field(
                result,
                chunk,
                "chunk_id",
            ),

            "verification": metadata.get(
                "verification",
                "not_verified",
            ),
        })

    if candidates:

        answer = (
            "PINOUT EXTRACTION NEEDS VERIFICATION\n\n"
            "The datasheet contains geometrically extracted "
            "pinout candidates, but these candidates have not "
            "been independently verified against the original "
            "diagram. Veltraxx will not present them as confirmed "
            "pin-number-to-function mappings."
        )

    else:

        answer = (
            "PINOUT EXTRACTION NEEDS VERIFICATION\n\n"
            "No usable pinout candidate records were found "
            "in the current retrieval index. The original "
            "datasheet diagram must be inspected or processed "
            "before pin assignments can be confirmed."
        )

    sources = []

    for candidate in candidates:

        sources.append({

            "document": candidate["document"],

            "page": candidate["page"],

            "section": "Pinout diagram",

            "chunk_id": candidate["chunk_id"],

            "verification": candidate["verification"],

            "similarity": None,
        })

    return {

        "question": query,

        "intent": "pinout",

        "answer": answer,

        "sources": sources,

        "verification_required": True,

        "candidate_count": len(candidates),
    }


# ============================================================
# 13. MAIN ANSWER GENERATION
# ============================================================

def generate_answer(
    query: str,
    retrieved_chunks=None,
) -> dict:

    query = str(query).strip()

    if not query:
        raise ValueError(
            "Question cannot be empty."
        )

    intent = detect_question_intent(query)

    # --------------------------------------------------------
    # RETRIEVE EVIDENCE
    # --------------------------------------------------------

    if retrieved_chunks is None:

        if intent in {
            "absolute_maximum_ratings",
            "operating_temperature",
            "power_dissipation",
            "input_bias_current",
            "input_offset_voltage",
        }:

            results = retrieve_hybrid(
                query,
                top_k=20,
                expand_tables=True,
            )

        elif intent == "pinout":

            results = retrieve_hybrid(
                query,
                top_k=8,
            )

        else:

            results = retrieve_hybrid(
                query,
                top_k=8,
                expand_tables=False,
            )

    else:

        results = retrieved_chunks

    # --------------------------------------------------------
    # PINOUT SAFETY
    # --------------------------------------------------------

    if intent == "pinout":

        return handle_pinout_question(
            query,
            results,
        )

    # --------------------------------------------------------
    # DETERMINISTIC TABLE LOOKUP
    # --------------------------------------------------------

    if intent in {
        "absolute_maximum_ratings",
        "operating_temperature",
        "power_dissipation",
        "input_bias_current",
        "input_offset_voltage",
    }:

        return build_deterministic_table_answer(
            query,
            intent,
            results,
        )

    # --------------------------------------------------------
    # GENERAL RAG
    # --------------------------------------------------------

    if not results:

        return {
            "question": query,
            "intent": intent,
            "answer": NOT_FOUND,
            "sources": [],
        }

    general_results = results[:MAX_GENERAL_SOURCES]

    context = prepare_context(general_results)

    if not context.strip():

        return {
            "question": query,
            "intent": intent,
            "answer": NOT_FOUND,
            "sources": [],
        }

    prompt = build_prompt(
        query=query,
        context=context,
        intent=intent,
    )

    try:

        response = ollama.generate(

            model=LLM_MODEL,

            prompt=prompt,

            think=False,

            stream=False,

            options={
                "num_predict": 256,
                "temperature": 0.1,
            },
        )

        answer = response.get(
            "response",
            "",
        ).strip()

    except Exception as error:

        print(
            f"LLM generation failed: {error}"
        )

        return {
            "question": query,
            "intent": intent,
            "answer": "ANSWER GENERATION FAILED. PLEASE RETRY.",
            "sources": [],
            "error": str(error),
        }

    if not answer:
        answer = NOT_FOUND

    if NOT_FOUND in answer.upper():
        sources = []
    else:
        sources = prepare_sources(general_results)

    return {

        "question": query,

        "intent": intent,

        "answer": answer,

        "sources": sources,

        "answer_method": "hybrid_rag",
    }


import re
import json
import ollama
import copy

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

    # Absolute maximum ratings
    absolute_maximum_terms = [
        "absolute maximum",
        "maximum ratings",
        "absolute ratings",
        "maximum supply voltage",
        "maximum input voltage",
        "maximum differential input voltage",
        "maximum output current",
        "maximum input current",
        "maximum power dissipation",
        "storage temperature",
        "maximum junction temperature",
        "maximum operating voltage",
        "differential input voltage"
    ]

    if any(term in query for term in absolute_maximum_terms):
        return "absolute_maximum_ratings"

    # Operating temperature
    if any(term in query for term in [
        "operating temperature",
        "ambient temperature",
        "operating free-air temperature",
    ]):
        return "operating_temperature"

    # Power dissipation
    if "power dissipation" in query:
        return "power_dissipation"

    # Input bias current
    if any(term in query for term in [
        "input bias current",
        "bias current",
        "ibias",
    ]):
        return "input_bias_current"

    # Input offset voltage
    if any(term in query for term in [
        "input offset voltage",
        "offset voltage",
    ]) or re.search(r"\bvos\b", query):
        return "input_offset_voltage"

    # Pinout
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

    explicit = (
        values.get("PARAMETER_NAME")
        or values.get("PARAMETER")
    )

    if explicit:
        return explicit

    first_column = str(
        values.get("unnamed_column") or ""
    ).strip()

    # Some datasheets place the symbol in the first
    # unnamed column and the parameter name in the next.
    compact = re.sub(r"\s+", "", first_column)

    is_symbol = bool(
        re.fullmatch(r"[A-Z][A-Z0-9_]{0,11}", compact)
    )

    if is_symbol:
        for key in (
            "unnamed_column_2",
            "unnamed_column_3",
            "unnamed_column_4",
        ):
            candidate = str(values.get(key) or "").strip()

            if candidate and candidate not in ("—", "-"):
                return candidate

    return (
        first_column
        or values.get("unnamed_column_2")
        or values.get("unnamed_column_3")
        or ""
    )

def clean_parameter_name(values):

    parameter = str(
        get_parameter_name(values) or ""
    ).strip()

    # Normalize PDF line breaks and whitespace.
    parameter = re.sub(r"\s+", " ", parameter)

    # Unnamed columns may contain:
    # Parameter name, followed by its symbol.
    # Keep only the descriptive parameter name.
    if (
        not values.get("PARAMETER_NAME")
        and not values.get("PARAMETER")
        and values.get("unnamed_column")
    ):
        parameter = parameter.split(",", 1)[0].strip()

    return parameter

def get_resolved_parameter(result, values):
    """
    Return the recovered parameter name for a continuation row,
    falling back to the parameter extracted from the original values.
    """

    chunk = get_chunk(result)
    metadata = chunk.get("metadata", {})

    return (
        metadata.get("resolved_parameter")
        or get_parameter_name(values)
    )

def get_record_description(values, parameter_override=None):

    fields = [
        parameter_override or get_parameter_name(values),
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

    rating = str(values.get("RATING") or "").strip()
    minimum = str(values.get("MIN") or "").strip()
    maximum = str(values.get("MAX") or "").strip()

    unit = str(values.get("UNIT") or "").strip()

    # Handle NE555-style ratings.
    if rating:
        rating = re.sub(r"\s+", " ", rating).strip()
        rating = re.sub(r"V\s*CC", "VCC", rating, flags=re.IGNORECASE)

        if rating.upper() == "VCC" and unit.upper() == "V":
            return "VCC (equal to supply voltage)"

        return f"{rating} {unit}".strip()

    # Handle tables containing minimum and maximum columns.
    if minimum and maximum:
        return f"{minimum} to {maximum} {unit}".strip()

    # Handle maximum-only records.
    if maximum:
        return f"{maximum} {unit}".strip()

    # Handle minimum-only records.
    if minimum:
        return f"{minimum} {unit}".strip()

    return unit or "Not specified"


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

def matches_absolute_maximum_parameter(
    values,
    query,
    parameter_override=None,
):

    parameter = get_record_description(
        values,
        parameter_override=parameter_override,
    )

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
        return (
            "operating ambient temperature" in parameter
            or "operating free air temperature" in parameter
        )

    return (
    "absolute maximum ratings" in query
    or "all absolute maximum" in query
    or "absolute maximum ratings table" in query
    or "complete absolute maximum ratings" in query
    )


def get_absolute_maximum_pages(document_id):
    """
    Return page numbers whose page text explicitly identifies
    the Absolute Maximum Ratings section.
    """

    pages = set()

    for document in list_documents():

        if document.get("document_id") != document_id:
            continue

        chunks_path = document.get("chunks_path")

        if not chunks_path:
            return pages

        path = Path(chunks_path)

        if not path.is_file():
            return pages

        try:
            with path.open("r", encoding="utf-8") as file:
                data = json.load(file)
        except (OSError, json.JSONDecodeError):
            return pages

        chunks = (
            data if isinstance(data, list)
            else data.get("chunks", [])
        )

        for chunk in chunks:

            if chunk.get("chunk_type") != "page_text":
                continue

            content = get_content_text(chunk)
            match = re.search(
                r"Page:\s*(\d+)",
                content,
                flags=re.IGNORECASE,
            )

            if not match:
                continue

            if re.search(
            r"(?:^|\n)\s*(?:\d+(?:\.\d+)*\s+)?ABSOLUTE MAXIMUM RATINGS\s*(?:\n|$)",
            content,
            flags=re.IGNORECASE,
            ):
                pages.add(int(match.group(1)))

    return pages


def select_absolute_maximum_records(results, query):

    requested_part = get_requested_part(query)

    if requested_part is None:
        return []

    # Identify exactly one registered document for this IC.
    matching_documents = []

    for document in load_registered_documents():

        identifiers = extract_family_identifiers(document)

        if extract_part_number(query, identifiers) == requested_part:
            matching_documents.append(document)

    if len(matching_documents) != 1:
        return []

    target_document_id = matching_documents[0].get("document_id")

    # Load all table records from registered documents.
    all_records = load_all_registered_table_records()

    selected = []
    seen = set()

    # Track parameter labels independently for each page and table.
    last_parameter_by_table = {}

    for result in all_records:

        chunk = get_chunk(result)

        document_id = (
            result.get("document_id")
            or chunk.get("document_id")
        )

        if document_id != target_document_id:
            continue

        values = get_table_values(result)

        if values is None:
            continue

        metadata = chunk.get("metadata", {})

        # --------------------------------------------------------
        # RESOLVE PARAMETER LABELS FOR CONTINUATION ROWS
        # --------------------------------------------------------

        source_excerpt = str(
            metadata.get("source_excerpt", "")
        )

        page_match = re.search(
            r"Page:\s*(\d+)",
            source_excerpt,
        )

        page_number = (
            page_match.group(1)
            if page_match
            else None
        )

        table_key = (
            document_id,
            page_number,
            metadata.get("table_index"),
        )

        current_parameter = str(
            values.get("unnamed_column") or ""
        ).strip()

        if current_parameter:
            last_parameter_by_table[table_key] = current_parameter

        resolved_parameter = (
            current_parameter
            or last_parameter_by_table.get(table_key, "")
        )

        # --------------------------------------------------------
        # FILTER ROWS BY EXACT DEVICE IDENTIFIERS
        # --------------------------------------------------------

        device_group = str(
            values.get("unnamed_column_3") or ""
        ).upper()

        if device_group:

            declared_devices = set(
                re.findall(
                    r"\b[A-Z][A-Z0-9]*\b",
                    device_group,
                )
            )

            if requested_part.upper() not in declared_devices:
                continue

        # --------------------------------------------------------
        # MATCH THE REQUESTED PARAMETER
        # --------------------------------------------------------

        if not matches_absolute_maximum_parameter(
            values,
            query,
            parameter_override=resolved_parameter,
        ):
            continue

        # Only accept Absolute Maximum Ratings records.
        section = normalize_parameter(
            metadata.get("table_section")
            or chunk.get("section")
            or ""
        )

        if "absolute maximum ratings" not in section:
            continue

        # --------------------------------------------------------
        # VALIDATE RATING VALUES
        # --------------------------------------------------------

        rating = str(
            values.get("RATING") or ""
        ).strip()

        minimum = str(
            values.get("MIN") or ""
        ).strip()

        maximum = str(
            values.get("MAX") or ""
        ).strip()

        if not (rating or minimum or maximum):
            continue

        # --------------------------------------------------------
        # DUPLICATE DETECTION
        # --------------------------------------------------------

        key = (
            document_id,
            metadata.get("table_index"),
            page_number,
            resolved_parameter,
            values.get("SYMBOL"),
            rating,
            minimum,
            maximum,
            values.get("PACKAGE"),
        )

        if key in seen:
            continue

        seen.add(key)

        # --------------------------------------------------------
        # PRESERVE ORIGINAL DATA; ATTACH RESOLVED LABEL TO COPY
        # --------------------------------------------------------

        record_copy = copy.deepcopy(result)

        copied_chunk = get_chunk(record_copy)

        copied_chunk.setdefault("metadata", {})[
            "resolved_parameter"
        ] = resolved_parameter

        selected.append(record_copy)

    return selected





# ============================================================
# 6. REGISTERED DOCUMENT TABLE RECORD LOADING
# ============================================================

def load_all_registered_table_records():
    """
    Load every table record from successfully registered
    datasheets.

    Supports both:
        JSON list root
        JSON dictionary containing a chunks list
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

        if isinstance(data, list):
            chunks = data

        elif isinstance(data, dict):
            chunks = data.get("chunks", [])

        else:
            continue

        for chunk in chunks:

            if not isinstance(chunk, dict):
                continue

            if chunk.get("chunk_type") != "table_record":
                continue

            chunk_copy = dict(chunk)

            chunk_copy["document_id"] = document.get(
                "document_id"
            )

            chunk_copy["document"] = document.get(
                "original_filename",
                data.get("document_name", "")
                if isinstance(data, dict)
                else "",
            )

            results.append({
                "chunk": chunk_copy,
                "document_id": document.get("document_id"),
                "document": chunk_copy["document"],
                "ranking_score": 1.0,
            })

    return results


# ============================================================
# 7. OPERATING TEMPERATURE LOOKUP
# ============================================================

def select_operating_temperature_records(results, query):
    """
    Select operating-temperature records for exactly one device family.

    Supports:
    - Registered device identifiers.
    - Suffix variants evidenced by orderable-part tables.
    - Legacy operating-temperature tables.
    - Strict separation of ambiguous base-family queries.
    """

    all_records = load_all_registered_table_records()
    matching_documents = []

    for document in load_registered_documents():

        document_id = document.get("document_id")
        identifiers = extract_family_identifiers(document)

        orderable_parts = []

        for record in all_records:

            record_chunk = get_chunk(record)

            record_document_id = (
                record.get("document_id")
                or record_chunk.get("document_id")
            )

            if record_document_id != document_id:
                continue

            values = get_table_values(record) or {}

            orderable = str(
                values.get("Orderable part number") or ""
            ).upper().strip()

            if orderable and values.get("Op temp (°C)") not in (None, ""):
                orderable_parts.append(orderable)

        # Infer one-letter suffix families only from base identifiers.
        # Do not derive false children such as TL081HI from TL081HIDBVR.
        inferred_families = set()

        registered = sorted(
            {identifier.upper() for identifier in identifiers},
            key=len,
        )

        base_identifiers = [
            identifier
            for identifier in registered
            if not any(
                len(other) < len(identifier)
                and identifier.startswith(other)
                for other in registered
            )
        ]

        for base in base_identifiers:

            for part in orderable_parts:

                if (
                    part.startswith(base)
                    and len(part) > len(base)
                    and part[len(base)].isalpha()
                ):
                    inferred_families.add(
                        base + part[len(base)]
                    )

        requested_part = extract_part_number(
            query,
            identifiers,
        )

        # Recognize suffix families absent from the registry,
        # but only when orderable evidence supports them.
        if not requested_part:

            for candidate in sorted(
                inferred_families,
                key=len,
                reverse=True,
            ):

                pattern = (
                    r"(?<![A-Z0-9])"
                    + re.escape(candidate)
                    + r"(?![A-Z0-9])"
                )

                if re.search(pattern, str(query).upper()):
                    requested_part = candidate
                    break

        if not requested_part:
            continue

        requested_part = requested_part.upper()

        # A registered base identifier is ambiguous when the
        # datasheet contains distinct registered/inferred children.

        matching_documents.append({
            "document_id": document_id,
            "filename": document.get("filename"),
            "part_number": requested_part,
        })

    # Never mix specifications from different documents.
    if len(matching_documents) != 1:
        return []

    target = matching_documents[0]

    selected = []
    seen = set()
    previous_parameters = {}

    requested_family = target["part_number"]
    registered_identifiers = {
        identifier.upper()
        for identifier in extract_family_identifiers(
            next(
                document
                for document in load_registered_documents()
                if document.get("document_id") == target["document_id"]
            )
        )
    }

    child_families = {
        identifier
        for identifier in registered_identifiers
        if (
            identifier.startswith(requested_family)
            and len(identifier) > len(requested_family)
        )
    }
    orderable_pattern = (
        r"^"
        + re.escape(requested_family)
        + r"[A-Z0-9]*(?:\.[A-Z0-9]+)?$"
    )

    for result in all_records:

        chunk = get_chunk(result)
        values = get_table_values(result)

        if values is None:
            continue

        document_id = (
            result.get("document_id")
            or chunk.get("document_id")
        )

        if document_id != target["document_id"]:
            continue

        page = get_source_field(result, chunk, "page")

        metadata = chunk.get("metadata", {})

        table_index = metadata.get(
            "table_index",
            chunk.get("table_index"),
        )

        table_key = (
            document_id,
            page,
            table_index,
        )

        # ----------------------------------------------------
        # ORDERABLE PARTS TABLE
        # ----------------------------------------------------

        orderable_part = str(
            values.get("Orderable part number") or ""
        ).upper().strip()

        operating_temp = values.get("Op temp (°C)")

        if (
            orderable_part
            and operating_temp not in (None, "")
            and re.fullmatch(orderable_pattern, orderable_part)
            and not any(
                orderable_part.startswith(child)
                for child in child_families
            )
        ):

            key = (
                document_id,
                get_source_field(result, chunk, "chunk_id"),
            )

            if key not in seen:
                seen.add(key)
                selected.append(result)

            continue

        # ----------------------------------------------------
        # LEGACY OPERATING-TEMPERATURE TABLES
        # ----------------------------------------------------

        parameter_value = get_parameter_name(values)
        parameter = normalize_parameter(parameter_value)

        if parameter:
            previous_parameters[table_key] = parameter
        else:
            parameter = previous_parameters.get(table_key, "")

        if "operating" not in parameter:
            continue

        if "temperature" not in parameter:
            continue

        variant = str(
            values.get("DEVICE_VARIANT")
            or values.get("unnamed_column_3")
            or ""
        ).upper().strip()

        variant_pattern = (
            r"(?<![A-Z0-9])"
            + re.escape(requested_family)
            + r"(?![A-Z0-9])"
        )

        if not re.search(variant_pattern, variant):
            continue

        key = (
            document_id,
            get_source_field(result, chunk, "chunk_id"),
        )

        if key in seen:
            continue

        seen.add(key)
        selected.append(result)

    temperature_ranges = {
        str(
            (get_table_values(record) or {}).get("Op temp (°C)")
        ).strip()
        for record in selected
        if (get_table_values(record) or {}).get("Op temp (°C)") not in (None, "")
    }

    if len(temperature_ranges) > 1:
        return []
    return selected


# 8. POWER DISSIPATION
# ============================================================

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
# 9. DEVICE-SPECIFIC TABLE LOOKUP
# ============================================================

def get_device_column_groups(values):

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

    matching = []

    for document in load_registered_documents():

        identifiers = extract_family_identifiers(document)

        part = extract_part_number(
            query,
            identifiers,
        )

        if part:
            matching.append(part)

    if len(set(matching)) != 1:
        return None

    return matching[0]


def get_specification_symbol(values):
    raw_symbol = (
        values.get("SYMBOL")
        or values.get("PARAMETER")
        or ""
    )

    return re.sub(
        r"[^A-Z0-9]",
        "",
        str(raw_symbol).upper(),
    )

def section_matches_requested_part(section, requested_part):
    """
    Enforce device-family scope declared by a table section.

    Examples:
        TL08XH + TL081H -> True
        TL08XH + TL081  -> False
        TL08XM + TL081M -> True
        TL08XC + TL081C -> True
    """

    section = str(section or "").upper()
    requested = re.sub(r"[^A-Z0-9]", "", str(requested_part).upper())

    device_tokens = re.findall(
        r"\b[A-Z]{1,10}\d[A-Z0-9]*\b",
        section,
    )

    # No device family declared: section does not restrict the record.
    if not device_tokens:
        return True

    for device in device_tokens:
        pattern = re.escape(device)

        # X is a digit wildcard in family notation (e.g. TL08XH).
        pattern = re.sub(
            r"(?<=\d)X(?=[A-Z])",
            r"[0-9]",
            pattern,
        )

        if re.fullmatch(pattern, requested):
            return True

    return False

def section_declares_device_family(section):
    return bool(
        re.findall(
            r"\b[A-Z]{1,10}\d[A-Z0-9]*\b",
            str(section or "").upper(),
        )
    )

def select_device_specification_records(
    results, query, expected_symbol, expected_parameter
):
    requested_part = get_requested_part(query)
    all_records = load_all_registered_table_records()

    if requested_part is None:
        return []

    matching_documents = [
        doc for doc in load_registered_documents()
        if extract_part_number(
            query, extract_family_identifiers(doc)
        ) == requested_part
    ]

    if len(matching_documents) != 1:
        return []

    target_id = matching_documents[0].get("document_id")
    selected = []
    seen = set()

    for result in all_records:
        chunk = get_chunk(result)
        if (result.get("document_id") or chunk.get("document_id")) != target_id:
            continue

        values = get_table_values(result)
        if values is None:
            continue

        symbol = get_specification_symbol(values)
        parameter = normalize_parameter(get_parameter_name(values))

        
        if symbol != expected_symbol:
            continue

        metadata = chunk.get("metadata", {})

        section = (
            chunk.get("section")
            or metadata.get("table_section")
            or metadata.get("section")
            or ""
        )

        # Reject records belonging to another device family.
        if not section_matches_requested_part(
            section,
            requested_part,
        ):
            continue

        groups = get_matching_device_groups(
            values,
            requested_part,
        )

        generic = (
            not groups
            and not str(values.get("DEVICE VARIANT", "")).strip()
            and section_declares_device_family(section)
            and section_matches_requested_part(section, requested_part)
            and any(
                str(values.get(k, "")).strip()
                for k in ("MIN", "TYP", "MAX")
            )
        )
        if not groups and not generic:
            continue

        key = (target_id, get_source_field(result, chunk, "chunk_id"))
        if key not in seen:
            seen.add(key)
            selected.append(result)

    return selected



def select_input_bias_current_records(results, query):

    return select_device_specification_records(
        results,
        query,
        expected_symbol="IB",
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
# 10. SPECIFICATION FORMATTING
# ============================================================

def get_specification_unit(group, symbol, all_results):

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
    result, all_results, requested_part
):
    values = get_table_values(result)
    if values is None:
        return []

    chunk = get_chunk(result)
    metadata = chunk.get("metadata", {})

    section = (
        chunk.get("section")
        or metadata.get("table_section")
        or metadata.get("section")
        or ""
    )

    # Reject an explicitly different device-family section.
    if (
        section_declares_device_family(section)
        and not section_matches_requested_part(section, requested_part)
    ):
        return []

    symbol = str(values.get("SYMBOL", "")).strip()
    groups = get_matching_device_groups(values, requested_part)

    generic = (
        not groups
        and not str(values.get("DEVICE VARIANT", "")).strip()
        and section_declares_device_family(section)
        and section_matches_requested_part(section, requested_part)
        and any(
            str(values.get(k, "")).strip()
            for k in ("MIN", "TYP", "MAX")
        )
    )
    if generic:
        groups = [f"{requested_part} device rating"]

    if generic:
        typical = str(values.get("TYP", "")).strip()
        maximum = str(values.get("MAX", "")).strip()
        minimum = str(values.get("MIN", "")).strip()
    else:
        typical = str(values.get(f"{group} Typ", "")).strip()
        maximum = str(values.get(f"{group} Max", "")).strip()
        minimum = str(values.get(f"{group} Min", "")).strip()

    lines = []
    conditions = str(
        values.get("TEST CONDITIONS", "") or values.get("CONDITIONS", "")
    ).strip()

    for group in groups:
        if generic:
            typical = str(values.get("TYP", "")).strip()
            maximum = str(values.get("MAX", "")).strip()
            minimum = str(values.get("MIN", "")).strip()
        else:
            typical = str(values.get(f"{group} Typ", "")).strip()
            maximum = str(values.get(f"{group} Max", "")).strip()
            minimum = str(values.get(f"{group} Min", "")).strip()

        if not any([typical, maximum, minimum]):
            continue

        unit = str(values.get("UNIT", "")).strip()
        if not unit:
            unit = get_specification_unit(group, symbol, all_results)

        lines.append(f"### {group}")
        lines.append(
            "Condition: " +
            ("Over-temperature conditions" if "over temp" in conditions.lower()
             else "Standard conditions")
        )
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
# 11. DETERMINISTIC TABLE FORMATTING
# ============================================================

def format_temperature_range(values):
    """
    Format operating-temperature table values consistently.
    Handles continuation rows where the unit is omitted.
    """

    raw = str(
        values.get("Op temp (°C)")
        or values.get("MIN")
        or values.get("RATING")
        or ""
    ).strip()

    unit = str(
        values.get("UNIT")
        or ""
    ).strip()

    if not unit:
        unit = "°C"

    raw = raw.replace("−", "-").replace("–", "-")

    numbers = re.findall(
        r"[-+]?\d+(?:\.\d+)?",
        raw,
    )

    if len(numbers) < 2:
        return None

    return f"{numbers[0]}°C to {numbers[1]}°C"

def format_table_record(result):

    values = get_table_values(result)

    if values is None:
        return None

    # --------------------------------------------------------
    # PARAMETER
    # --------------------------------------------------------

    parameter = (
    get_chunk(result)
    .get("metadata", {})
    .get("resolved_parameter")
    or clean_parameter_name(values)
)
    parameter = re.sub(r"\s+", " ", parameter)

    # --------------------------------------------------------
    # SYMBOL
    # --------------------------------------------------------
    # Never use unnamed_column as a symbol.
    # In some datasheets, it contains the parameter description.

    symbol = str(
        values.get("SYMBOL") or ""
    ).strip()

    symbol = re.sub(r"\s+", " ", symbol)

    # --------------------------------------------------------
    # RATING
    # --------------------------------------------------------

    rating = get_rating_text(values)

    rating = re.sub(
        r"\s+",
        " ",
        str(rating),
    ).strip()

    # Special handling for operating temperature.
    normalized_parameter = normalize_parameter(parameter)

    if (
        "operating" in normalized_parameter
        and "temperature" in normalized_parameter
    ):
        rating = (
            format_temperature_range(values)
            or rating
        )

    # --------------------------------------------------------
    # ADDITIONAL TABLE FIELDS
    # --------------------------------------------------------

    package = str(
        values.get("PACKAGE") or ""
    ).strip()

    variant = str(
        values.get("DEVICE_VARIANT")
        or values.get("unnamed_column_3")
        or ""
    ).strip()

    conditions = str(
        values.get("CONDITIONS")
        or values.get("TEST CONDITIONS")
        or ""
    ).strip()

    # Clean whitespace without joining separate words.
    package = re.sub(r"\s+", " ", package)
    variant = re.sub(r"\s+", " ", variant)
    conditions = re.sub(r"\s+", " ", conditions)

    # --------------------------------------------------------
    # BUILD OUTPUT
    # --------------------------------------------------------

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


# ============================================================
# 12. SOURCE METADATA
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
# 13. DETERMINISTIC TABLE ANSWER GENERATION
# ============================================================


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
        selected = select_power_dissipation_records(results)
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

    # Operating temperature: display one verified range.
    if intent == "operating_temperature":
        representative = selected[0]
        values = get_table_values(representative) or {}

        rating = (
            format_temperature_range(values)
            or get_rating_text(values)
        )

        variant = (
            values.get("Orderable part number")
            or values.get("DEVICE_VARIANT")
            or values.get("unnamed_column_3")
            or "Not specified"
        )

        if not rating or rating == "Not specified":
            return {
                "question": query,
                "intent": intent,
                "answer": NOT_FOUND,
                "sources": [],
                "answer_method": "deterministic_table_lookup",
            }

        answer_lines.extend([
            f"**Operating temperature range:** {rating}",
            f"**Representative orderable part:** {variant}",
        ])

        selected_sources = [representative]

    # Device-specific specifications.
    elif intent in {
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

        selected_sources = selected

    # Other deterministic table answers.
    else:
        record_number = 0

        for result in selected:
            record_text = format_table_record(result)

            if not record_text:
                continue

            record_number += 1
            answer_lines.append(f"### Record {record_number}")
            answer_lines.append(record_text)
            answer_lines.append("")

        selected_sources = selected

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
        "sources": prepare_sources(selected_sources),
        "answer_method": "deterministic_table_lookup",
    }



# ============================================================
# 15. PROMPT GENERATION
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
# 16. PINOUT SAFETY HANDLER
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
# 17. MAIN ANSWER GENERATION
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
    # DETERMINISTIC TABLE ANSWER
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

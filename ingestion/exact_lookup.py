
import json
import re
from pathlib import Path

from ingestion.document_registry import list_documents


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(value):
    return re.sub(
        r"\s+",
        " ",
        str(value or "")
    ).strip().lower()


# ============================================================
# DOCUMENT LOADING
# ============================================================

def load_registered_documents():
    """
    Load processed JSON files belonging to registered,
    successfully processed datasheets.
    """

    documents = []

    for entry in list_documents():

        if entry.get("status") != "ready":
            continue

        processed_path = entry.get("processed_path")

        if not processed_path:
            continue

        path = Path(processed_path)

        if not path.is_file():
            continue

        try:
            with path.open("r", encoding="utf-8") as file:
                document = json.load(file)

            document["document_id"] = entry["document_id"]
            document["filename"] = entry.get(
                "original_filename",
                document.get("filename", path.name)
            )

            documents.append(document)

        except (OSError, json.JSONDecodeError):
            continue

    return documents


# ============================================================
# FAMILY IDENTIFIER EXTRACTION
# ============================================================

def extract_family_identifiers(document):
    """
    Extract device-family identifiers from the first two pages.

    Supports:

    1. Slash-separated identifiers:
       LM124/224/324/324A

       Returns:
       LM124, LM224, LM324, LM324A

    2. Comma-separated identifiers:
       NA555, NE555, SA555, SE555

       Returns:
       NA555, NE555, SA555, SE555
    """

    pages = document.get("pages", [])

    if not pages:
        return []

    text = " ".join(
        str(page.get("text", ""))
        for page in pages[:2]
    ).upper()

    identifiers = []

    # --------------------------------------------------------
    # 1. Slash-separated family identifiers
    # --------------------------------------------------------

    slash_pattern = (
        r"\b[A-Z][A-Z0-9]*(?:\s*/\s*[A-Z0-9]+)+"
    )

    slash_sequences = re.findall(
        slash_pattern,
        text
    )

    for sequence in slash_sequences:

        tokens = re.split(
            r"\s*/\s*",
            sequence
        )

        current_prefix = ""

        for token in tokens:

            token = token.strip().upper()

            if not token:
                continue

            explicit = re.match(
                r"^([A-Z]+)(\d.*)$",
                token
            )

            if explicit:

                current_prefix = explicit.group(1)
                identifier = token

            elif token[0].isdigit() and current_prefix:

                identifier = current_prefix + token

            else:
                continue

            if identifier not in identifiers:
                identifiers.append(identifier)

    # --------------------------------------------------------
    # 2. Comma-separated family identifiers
    # --------------------------------------------------------

    comma_pattern = (
        r"\b[A-Z][A-Z0-9]*\d[A-Z0-9]*"
        r"(?:\s*,\s*[A-Z][A-Z0-9]*\d[A-Z0-9]*)+\b"
    )

    comma_sequences = re.findall(
        comma_pattern,
        text
    )

    for sequence in comma_sequences:

        tokens = [
            token.strip().upper()
            for token in sequence.split(",")
        ]

        for identifier in tokens:

            if re.fullmatch(
                r"[A-Z][A-Z0-9]*\d[A-Z0-9]*",
                identifier
            ):

                if identifier not in identifiers:
                    identifiers.append(identifier)

    return identifiers


# ============================================================
# PART NUMBER EXTRACTION
# ============================================================

def extract_part_number(question, family_identifiers):
    """
    Identify a requested part number.

    Longer identifiers are checked first so that LM324A
    is not incorrectly identified as LM324.
    """

    question = str(question).upper()

    for identifier in sorted(
        family_identifiers,
        key=len,
        reverse=True
    ):

        pattern = (
            r"(?<![A-Z0-9])"
            + re.escape(identifier)
            + r"(?![A-Z0-9])"
        )

        if re.search(pattern, question):
            return identifier

    return None


# ============================================================
# ORDER CODE DEVICE IDENTIFICATION
# ============================================================

def identify_order_code_device(
    order_code,
    family_identifiers
):

    order_code = str(order_code).strip().upper()

    matching_identifiers = [
        identifier
        for identifier in family_identifiers
        if order_code.startswith(identifier)
    ]

    if not matching_identifiers:
        return None

    return max(
        matching_identifiers,
        key=len
    )


def matches_exact_part(
    order_code,
    part_number,
    family_identifiers
):

    identified_device = identify_order_code_device(
        order_code,
        family_identifiers
    )

    return identified_device == part_number


# ============================================================
# PACKAGE MATCHING
# ============================================================

def package_matches(description, question):

    description = normalize_text(description)
    question = normalize_text(question)

    if re.search(r"\bplastic\b", question):

        if "plastic" not in description:
            return False

    if re.search(r"\bceramic\b", question):

        if "ceramic" not in description:
            return False

    if re.search(r"\bdip\b", question):

        if not any(term in description for term in [
            "dip",
            "dual in-line",
            "dual inline"
        ]):
            return False

    if (
        re.search(r"\bso\b", question)
        or "small outline" in question
    ):

        if "small outline" not in description:
            return False

    return True


# ============================================================
# SINGLE DOCUMENT LOOKUP
# ============================================================

def lookup_in_document(question, document):

    family_identifiers = extract_family_identifiers(
        document
    )

    if not family_identifiers:
        return None

    part_number = extract_part_number(
        question,
        family_identifiers
    )

    if not part_number:
        return None

    matches = []

    for page in document.get("pages", []):

        for table in page.get("tables", []):

            for record in table.get("records", []):

                values = record.get("values", {})

                order_code = str(
                    values.get("ORDER CODE", "")
                ).strip().upper()

                description = values.get(
                    "DESCRIPTION",
                    ""
                )

                if not order_code:
                    continue

                if not matches_exact_part(
                    order_code,
                    part_number,
                    family_identifiers
                ):
                    continue

                if not package_matches(
                    description,
                    question
                ):
                    continue

                matches.append({
                    "document": document.get("filename"),
                    "document_id": document.get("document_id"),
                    "page": page.get("page_number"),
                    "table_index": table.get("table_index"),
                    "source_row": record.get("source_row"),
                    "values": values
                })

    return {
        "part_number": part_number,
        "family_identifiers": family_identifiers,
        "records": matches
    }


# ============================================================
# EXACT DATASHEET LOOKUP
# ============================================================

def exact_lookup(question, data_path=None):

    question = question.strip()

    if not question:
        raise ValueError(
            "Question cannot be empty."
        )

    # Optional explicit path preserves compatibility with
    # existing tests and direct file-based lookups.

    if data_path is not None:

        path = Path(data_path)

        if not path.is_file():
            raise FileNotFoundError(
                f"Processed datasheet not found: {path}"
            )

        with path.open("r", encoding="utf-8") as file:
            documents = [json.load(file)]

    else:
        documents = load_registered_documents()

    if not documents:

        return {
            "status": "not_found",
            "message": "NOT FOUND IN PROVIDED DATASHEET",
            "records": []
        }

    all_matches = []
    identified_part = None
    all_family_identifiers = []

    for document in documents:

        result = lookup_in_document(
            question,
            document
        )

        if result is None:
            continue

        identified_part = result["part_number"]

        for identifier in result["family_identifiers"]:

            if identifier not in all_family_identifiers:
                all_family_identifiers.append(identifier)

        all_matches.extend(
            result["records"]
        )

    if not all_matches:

        return {
            "status": "not_found",
            "message": "NOT FOUND IN PROVIDED DATASHEET",
            "part_number": identified_part,
            "family_identifiers": all_family_identifiers,
            "records": []
        }

    return {
        "status": "found",
        "part_number": identified_part,
        "family_identifiers": all_family_identifiers,
        "records": all_matches
    }


# ============================================================
# COMMAND LINE INTERFACE
# ============================================================

if __name__ == "__main__":

    while True:

        question = input(
            "\nAsk exact datasheet lookup (or type 'exit'): "
        ).strip()

        if question.lower() == "exit":

            print("Exiting exact lookup.")
            break

        try:

            result = exact_lookup(question)

            print(json.dumps(
                result,
                indent=2,
                ensure_ascii=False
            ))

        except Exception as error:

            print("ERROR:", error)

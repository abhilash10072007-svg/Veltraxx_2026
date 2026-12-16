
import json
from pathlib import Path

from ingestion.pdf_extractor import extract_pdf
from ingestion.table_normalizer import (
    normalize_table,
    clean_cell,
    expand_aligned_values
)
from ingestion.pinout_extractor import extract_pinouts
from ingestion.geometry_table_reconstructor import reconstruct_electrical_table


# ============================================================
# 1. TABLE DETECTION
# ============================================================

def is_electrical_characteristics_table(raw_rows):
    """
    Identify electrical characteristics tables.

    This is a structural heuristic, not an IC-specific rule.
    """

    if not raw_rows or len(raw_rows[0]) < 3:
        return False

    first_row = [
        clean_cell(value).upper()
        for value in raw_rows[0]
    ]

    return (
        first_row[0] == "SYMBOL"
        and first_row[1] == "PARAMETER"
        and first_row[2] == "TEST CONDITIONS"
    )


# ============================================================
# 2. TABLE RECORD EXPANSION
# ============================================================

def expand_table_records(records, headers):
    """
    Expand recognized multiline table records.

    Original records are preserved separately.
    """

    expanded_records = []

    for record in records:

        values = record["values"]

        parameter = values.get("PARAMETER", "")
        parameter_lower = parameter.lower()

        # ----------------------------------------------------
        # Maximum power dissipation
        # ----------------------------------------------------

        if "maximum power dissipation" in parameter_lower:

            expanded = expand_aligned_values(
                record,
                "PARAMETER",
                "RATING",
                group_field="PACKAGE"
            )

            if expanded:

                for item in expanded:

                    item["values"]["PARAMETER_NAME"] = (
                        "Maximum power dissipation"
                    )

                    lines = [
                        line.strip()
                        for line in parameter.splitlines()
                        if line.strip()
                    ]

                    if len(lines) > 1:
                        item["values"]["CONDITIONS"] = lines[1]

                expanded_records.extend(expanded)
                continue

        # ----------------------------------------------------
        # Operating ambient temperature range
        # ----------------------------------------------------

        if "operating ambient temperature range" in parameter_lower:

            expanded = expand_aligned_values(
                record,
                "PARAMETER",
                "RATING",
                group_field="DEVICE_VARIANT"
            )

            if expanded:

                for item in expanded:

                    item["values"]["PARAMETER_NAME"] = (
                        "Operating ambient temperature range"
                    )

                expanded_records.extend(expanded)
                continue

        # ----------------------------------------------------
        # Preserve original record
        # ----------------------------------------------------

        expanded_records.append({
            **record,
            "expanded": False
        })

    return expanded_records


# ============================================================
# 3. DOCUMENT PROCESSING
# ============================================================

def process_document(pdf_path):
    """
    Process an arbitrary IC datasheet PDF.

    Pipeline:
        1. PDF extraction
        2. Table normalization
        3. Structured record expansion
        4. Page-wise document construction
        5. Pinout candidate extraction
    """

    extracted = extract_pdf(pdf_path)

    processed_pages = []

    for page in extracted["pages"]:

        processed_tables = []

        for table in page["tables"]:

            raw_rows = table["rows"]

            # ------------------------------------------------
            # Try geometry reconstruction for electrical tables
            # ------------------------------------------------

            geometry_result = reconstruct_electrical_table(table)

            if geometry_result["success"]:

                normalized = {
                    "headers": geometry_result["headers"],
                    "records": geometry_result["records"],
                    "raw_rows": raw_rows,
                    "header_detection": {
                        "method": "pdf_geometry",
                        "success": True
                    }
                }

                # Geometry reconstruction already creates individual
                # rating records. Do not expand them a second time.
                expanded_records = normalized["records"]

            else:

                # ------------------------------------------------
                # Existing normalization fallback
                # ------------------------------------------------

                if is_electrical_characteristics_table(raw_rows):

                    normalized = normalize_table(
                        raw_rows,
                        header_rows="auto",
                        carry_forward_columns=(0, 1),
                        continuation_trigger_column=2
                    )

                else:

                    normalized = normalize_table(
                        raw_rows,
                        header_rows="auto",
                        carry_forward_columns=(),
                        continuation_trigger_column=0
                    )

                expanded_records = expand_table_records(
                    normalized["records"],
                    normalized["headers"]
                )

            processed_tables.append({

                "table_index": table["table_index"],

                "page_number": page["page_number"],

                "bbox": table["bbox"],

                "header_detection": normalized["header_detection"],

                "headers": normalized["headers"],

                "records": normalized["records"],

                "expanded_records": expanded_records,

                "raw_rows": normalized["raw_rows"]
            })

        # ----------------------------------------------------
        # Preserve every page
        # ----------------------------------------------------

        processed_pages.append({

            "page_number": page["page_number"],

            "text": page["text"],

            "character_count": page["character_count"],

            "non_table_text": page["non_table_text"],

            "non_table_words": page["non_table_words"],

            "tables": processed_tables,

            "table_count": len(processed_tables)
        })

    # --------------------------------------------------------
    # PINOUT CANDIDATE EXTRACTION
    # --------------------------------------------------------

    pinouts = extract_pinouts({
        "pages": processed_pages
    })

    return {

        "schema_version": "1.3",

        "filename": extracted["filename"],

        "total_pages": extracted["total_pages"],

        "metadata": extracted["metadata"],

        "pages": processed_pages,

        # Geometrically extracted, unverified pinout candidates
        "pinouts": pinouts
    }


# ============================================================
# 4. SAVE PROCESSED DOCUMENT
# ============================================================

def save_processed_document(
    document,
    output_dir="data/processed",
    document_id=None
):
    """
    Save processed document JSON.

    UUID filenames prevent uploaded documents with the
    same original filename from overwriting each other.
    """

    output_path = Path(output_dir)

    output_path.mkdir(
        parents=True,
        exist_ok=True
    )

    if document_id:

        filename = f"{document_id}.json"

    else:

        filename = (
            Path(document["filename"]).stem + ".json"
        )

    json_path = output_path / filename

    with json_path.open("w", encoding="utf-8") as file:

        json.dump(
            document,
            file,
            indent=4,
            ensure_ascii=False
        )

    return json_path


# ============================================================
# 5. PROCESSING STATISTICS
# ============================================================

def get_processing_statistics(document):
    """
    Calculate document processing statistics.
    """

    total_tables = sum(
        page["table_count"]
        for page in document["pages"]
    )

    total_records = sum(
        len(table["records"])
        for page in document["pages"]
        for table in page["tables"]
    )

    total_expanded_records = sum(
        len(table["expanded_records"])
        for page in document["pages"]
        for table in page["tables"]
    )

    total_characters = sum(
        page["character_count"]
        for page in document["pages"]
    )

    pinout_diagrams = document.get("pinouts", [])

    total_pin_candidates = sum(
        len(diagram.get("records", []))
        for diagram in pinout_diagrams
    )

    return {

        "total_pages": document["total_pages"],

        "total_characters": total_characters,

        "total_tables": total_tables,

        "total_normalized_records": total_records,

        "total_expanded_records": total_expanded_records,

        "total_pinout_diagrams": len(pinout_diagrams),

        "total_pinout_candidates": total_pin_candidates
    }


# ============================================================
# 6. LOCAL TESTING
# ============================================================

if __name__ == "__main__":

    pdf_path = "data/uploads/LM324.PDF"

    document = process_document(pdf_path)

    saved_path = save_processed_document(document)

    statistics = get_processing_statistics(document)

    print("\nDOCUMENT PROCESSING COMPLETED")
    print("--------------------------------")

    print("Filename:", document["filename"])

    print("Saved JSON:", saved_path)

    for key, value in statistics.items():

        print(f"{key}: {value}")

    print("\nPINOUT EXTRACTION")
    print("--------------------------------")

    print(json.dumps(
        document["pinouts"],
        indent=2,
        ensure_ascii=False
    ))

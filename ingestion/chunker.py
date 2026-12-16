
import json
import re

from pathlib import Path


# ============================================================
# 1. GENERIC SECTION DETECTION
# ============================================================

def normalize_heading(text: str) -> str:

    text = re.sub(r"\s+", " ", text)

    return text.strip(" :-\t").upper()



def detect_page_sections(page: dict) -> list[str]:
    """
    Detect section headings, including numbered headings
    with optional device-family scope.
    """

    text = page.get("text", "")

    known_terms = [
        "DESCRIPTION",
        "FEATURES",
        "APPLICATIONS",
        "PIN CONFIGURATION",
        "PIN ASSIGNMENT",
        "PINOUT",
        "PIN DESCRIPTION",
        "FUNCTIONAL DESCRIPTION",
        "BLOCK DIAGRAM",
        "FUNCTIONAL BLOCK DIAGRAM",
        "ORDERING INFORMATION",
        "ABSOLUTE MAXIMUM RATINGS",
        "ESD RATINGS",
        "RECOMMENDED OPERATING CONDITIONS",
        "OPERATING CONDITIONS",
        "ELECTRICAL CHARACTERISTICS",
        "DC ELECTRICAL CHARACTERISTICS",
        "AC ELECTRICAL CHARACTERISTICS",
        "THERMAL CHARACTERISTICS",
        "PACKAGE INFORMATION",
        "PACKAGE DIMENSIONS",
        "TYPICAL PERFORMANCE CHARACTERISTICS",
        "APPLICATION CIRCUITS",
        "EQUIVALENT CIRCUIT",
        "TIMING DIAGRAM",
        "REGISTER MAP",
        "REGISTER DESCRIPTION",
        "REVISION HISTORY"
    ]

    detected = []

    for raw_line in text.splitlines():

        line = normalize_heading(raw_line)

        # Remove section numbering, e.g. 5.7 or 3.2.1.
        line = re.sub(
            r"^\d+(?:\.\d+)*\s*",
            "",
            line
        )

        for term in known_terms:

            if re.match(
                rf"^{re.escape(term)}(?:\b|:)",
                line
            ):
                if line not in detected:
                    detected.append(line)
                break

    return detected



def get_primary_section(page: dict) -> str:

    sections = detect_page_sections(page)

    if sections:
        return sections[0]

    return "UNCLASSIFIED"


# ============================================================
# 2. TABLE-LEVEL SECTION DETECTION
# ============================================================

def get_table_section(table: dict, page: dict) -> str:
    """
    Identify the nearest recognized section heading above
    a table using the vertical coordinates of non-table words.

    This allows multiple tables on the same page to belong
    to different sections.
    """

    table_bbox = table.get("bbox")

    if not table_bbox or len(table_bbox) < 2:
        return "UNCLASSIFIED"

    table_top = float(table_bbox[1])

    words = page.get("non_table_words", [])

    positioned_words = []

    for word in words:

        bbox = word.get("bbox")

        if not bbox or len(bbox) < 2:
            continue

        y = float(bbox[1])

        word_text = str(
            word.get("text", "")
        ).strip()

        if word_text and y < table_top:

            positioned_words.append(
                (y, word_text)
            )

    positioned_words.sort(
        key=lambda item: item[0]
    )

    # Reconstruct lines using vertical word positions.
    lines = []

    for y, word_text in positioned_words:

        if (
            not lines
            or abs(y - lines[-1]["y"]) > 2.5
        ):

            lines.append({
                "y": y,
                "words": [word_text]
            })

        else:

            lines[-1]["words"].append(word_text)

    current_section = "UNCLASSIFIED"

    for line in lines:

        heading = " ".join(
            line["words"]
        ).strip()

        # Remove section numbering, e.g. "5.1 ".
        heading = re.sub(
            r"^\d+(?:\.\d+)*\s+",
            "",
            heading
        )

        detected = detect_page_sections({
            "text": heading
        })

        if detected:

            current_section = detected[0]

    return current_section


# ============================================================
# 3. TABLE RECORD CHUNKING
# ============================================================

def chunk_table_records(
    document_name: str,
    page: dict
) -> list[dict]:

    chunks = []

    page_number = page["page_number"]

    for table in page["tables"]:

        table_index = table["table_index"]

        headers = table["headers"]

        # Determine the section for this individual table.
        table_section = get_table_section(
            table,
            page
        )

        records = table.get(
            "expanded_records",
            table["records"]
        )

        for record_index, record in enumerate(
            records,
            start=1
        ):

            values = record["values"]

            if "PARAMETER_NAME" in values:

                display_headers = [
                    header
                    for header in headers
                    if header != "PARAMETER"
                ]

            else:

                display_headers = list(headers)

            for field in values:

                if (
                    "PARAMETER_NAME" in values
                    and field == "PARAMETER"
                ):
                    continue

                if field not in display_headers:
                    display_headers.append(field)

            content_lines = [
                f"Document: {document_name}",
                f"Page: {page_number}",
                f"Table: {table_index}",
                f"Section: {table_section}",
                "Chunk type: table_record",
                ""
            ]

            for header in display_headers:

                value = values.get(
                    header,
                    ""
                )

                if (
                    value is not None
                    and str(value).strip()
                ):

                    content_lines.append(
                        f"{header}: {value}"
                    )

            content = "\n".join(
                content_lines
            )

            chunk_id = (
                f"{Path(document_name).stem}"
                f"_P{page_number}"
                f"_T{table_index}"
                f"_R{record_index}"
            )

            chunks.append({

                "chunk_id": chunk_id,

                "document_name": document_name,

                "page_number": page_number,

                "section": table_section,

                "chunk_type": "table_record",

                "content": content,

                "metadata": {

                    "table_index": table_index,

                    "record_index": record_index,

                    "source_row": record.get(
                        "source_row"
                    ),

                    "headers": display_headers,

                    "values": values,

                    "expanded": record.get(
                        "expanded",
                        False
                    ),

                    "bbox": table.get("bbox"),

                    "table_section": table_section,

                    "source_excerpt": content
                }
            })

    return chunks


# ============================================================
# 4. PINOUT CANDIDATE CHUNKING
# ============================================================

def chunk_pinout_candidates(
    document_name: str,
    document: dict
) -> list[dict]:
    """
    Create individual chunks for extracted pinout candidates.

    IMPORTANT:
    These are unverified geometric candidates.
    They must not be treated as confirmed pin assignments.
    """

    chunks = []

    pinouts = document.get(
        "pinouts",
        []
    )

    for diagram_index, diagram in enumerate(
        pinouts,
        start=1
    ):

        page_number = diagram.get(
            "page_number"
        )

        status = diagram.get(
            "status",
            "needs_verification"
        )

        for record in diagram.get("records", []):

            pin_number = record.get(
                "pin_number"
            )

            label = str(
                record.get("label", "")
            ).strip()

            if pin_number is None or not label:
                continue

            bbox = record.get("bbox")

            content = (
                f"Document: {document_name}\n"
                f"Page: {page_number}\n"
                f"Chunk type: pinout_candidate\n"
                f"Extraction status: {status}\n"
                f"Verification: NOT VERIFIED\n"
                f"Pin number: {pin_number}\n"
                f"Candidate function: {label}\n"
                f"Bounding box: {bbox}\n\n"
                "IMPORTANT: This is a geometrically reconstructed "
                "pinout candidate. It has not been independently "
                "verified against the original diagram. Do not "
                "present it as a confirmed pin assignment."
            )

            chunks.append({

                "chunk_id": (
                    f"{Path(document_name).stem}"
                    f"_P{page_number}"
                    f"_PINOUT_D{diagram_index}"
                    f"_N{pin_number}"
                ),

                "document_name": document_name,

                "page_number": page_number,

                "section": "PIN CONFIGURATION",

                "chunk_type": "pinout_candidate",

                "content": content,

                "metadata": {

                    "diagram_index": diagram_index,

                    "pin_number": pin_number,

                    "candidate_label": label,

                    "diagram_status": status,

                    "verification": "not_verified",

                    "bbox": bbox,

                    "problems": diagram.get(
                        "problems",
                        []
                    )
                }
            })

    return chunks


# ============================================================
# 5. PAGE TEXT CHUNKING
# ============================================================

def chunk_page_text(
    document_name: str,
    page: dict
) -> list[dict]:

    text = page.get(
        "non_table_text",
        ""
    ).strip()

    if not text:
        return []

    page_number = page["page_number"]

    content = (
        f"Document: {document_name}\n"
        f"Page: {page_number}\n"
        f"Chunk type: page_text\n\n"
        f"{text}"
    )

    return [{

        "chunk_id": (
            f"{Path(document_name).stem}"
            f"_P{page_number}_TEXT"
        ),

        "document_name": document_name,

        "page_number": page_number,

        "section": None,

        "chunk_type": "page_text",

        "content": content,

        "metadata": {

            "source_excerpt": text,

            "word_count": len(text.split()),

            "source_words": page.get(
                "non_table_words",
                []
            )
        }
    }]


# ============================================================
# 6. VISUAL REFERENCE CHUNKING
# ============================================================

def chunk_visual_references(
    document_name: str,
    manifest_path: str
) -> list[dict]:

    manifest_file = Path(
        manifest_path
    )

    if not manifest_file.exists():

        raise FileNotFoundError(
            f"Visual manifest not found: {manifest_file}"
        )

    with manifest_file.open(
        "r",
        encoding="utf-8"
    ) as file:

        manifest = json.load(file)

    chunks = []

    for page in manifest.get(
        "page_renders",
        []
    ):

        page_number = page["page_number"]

        image_path = page["path"]

        content = (
            f"Document: {document_name}\n"
            f"Page: {page_number}\n"
            f"Chunk type: visual_reference\n"
            f"Visual asset: {image_path}\n"
            f"Image dimensions: "
            f"{page['width']}x{page['height']}"
        )

        chunks.append({

            "chunk_id": (
                f"{Path(document_name).stem}"
                f"_P{page_number}_VISUAL"
            ),

            "document_name": document_name,

            "page_number": page_number,

            "section": None,

            "chunk_type": "visual_reference",

            "content": content,

            "metadata": {

                "image_path": image_path,

                "width": page["width"],

                "height": page["height"],

                "render_scale": manifest["render_scale"]
            }
        })

    return chunks


# ============================================================
# 7. UNIFIED DOCUMENT CHUNKING
# ============================================================

def build_document_chunks(
    document: dict,
    manifest_path: str,
    document_id: str | None = None
) -> dict:

    chunks = []

    document_name = document["filename"]

    document_key = (
        document_id
        if document_id
        else Path(document_name).stem
    )

    page_sections = {

        page["page_number"]: get_primary_section(page)

        for page in document["pages"]
    }

    # --------------------------------------------------------
    # Table and page-text chunks
    # --------------------------------------------------------

    for page in document["pages"]:

        section = page_sections[
            page["page_number"]
        ]

        table_chunks = chunk_table_records(
            document_key,
            page
        )

        text_chunks = chunk_page_text(
            document_key,
            page
        )

        # IMPORTANT:
        # Do not overwrite table-level section metadata.
        # Only page-text chunks receive the page's primary section.

        for chunk in text_chunks:

            chunk["section"] = section

        chunks.extend(table_chunks)

        chunks.extend(text_chunks)

    # --------------------------------------------------------
    # Visual-reference chunks
    # --------------------------------------------------------

    visual_chunks = chunk_visual_references(
        document_key,
        manifest_path
    )

    for chunk in visual_chunks:

        chunk["section"] = page_sections.get(
            chunk["page_number"],
            "UNCLASSIFIED"
        )

    chunks.extend(visual_chunks)

    # --------------------------------------------------------
    # Pinout candidate chunks
    # --------------------------------------------------------

    pinout_chunks = chunk_pinout_candidates(
        document_key,
        document
    )

    chunks.extend(pinout_chunks)

    # --------------------------------------------------------
    # Validation 1: Unique IDs
    # --------------------------------------------------------

    chunk_ids = [
        chunk["chunk_id"]
        for chunk in chunks
    ]

    if len(chunk_ids) != len(set(chunk_ids)):

        raise ValueError(
            "Duplicate chunk IDs detected."
        )

    # --------------------------------------------------------
    # Validation 2: Required fields
    # --------------------------------------------------------

    allowed_types = {

        "table_record",

        "page_text",

        "visual_reference",

        "pinout_candidate"
    }

    valid_pages = set(
        page_sections.keys()
    )

    for chunk in chunks:

        if not chunk.get("chunk_id"):
            raise ValueError(
                "Chunk ID is missing."
            )

        if not chunk.get("content", "").strip():

            raise ValueError(
                f"Empty chunk: {chunk['chunk_id']}"
            )

        if chunk["document_name"] != document_key:

            raise ValueError(
                f"Document mismatch: {chunk['chunk_id']}"
            )

        if chunk["chunk_type"] not in allowed_types:

            raise ValueError(
                f"Unknown chunk type: {chunk['chunk_id']}"
            )

        if chunk["page_number"] not in valid_pages:

            raise ValueError(
                f"Invalid page number: {chunk['chunk_id']}"
            )

        if not chunk.get("section"):

            raise ValueError(
                f"Section missing: {chunk['chunk_id']}"
            )

    # --------------------------------------------------------
    # Validation 3: Table metadata
    # --------------------------------------------------------

    for chunk in chunks:

        if chunk["chunk_type"] == "table_record":

            required_fields = [
                "table_index",
                "record_index",
                "headers",
                "values",
                "table_section",
                "bbox"
            ]

            metadata = chunk.get(
                "metadata",
                {}
            )

            for field in required_fields:

                if field not in metadata:

                    raise ValueError(
                        f"Missing table metadata '{field}' "
                        f"in {chunk['chunk_id']}"
                    )

    # --------------------------------------------------------
    # Validation 4: Visual assets
    # --------------------------------------------------------

    for chunk in visual_chunks:

        image_path = Path(
            chunk["metadata"]["image_path"]
        )

        if not image_path.exists():

            raise FileNotFoundError(
                f"Visual asset missing: {image_path}"
            )

    # --------------------------------------------------------
    # Validation 5: Pinout metadata
    # --------------------------------------------------------

    for chunk in pinout_chunks:

        metadata = chunk.get(
            "metadata",
            {}
        )

        if metadata.get("verification") != "not_verified":

            raise ValueError(
                f"Unexpected pinout verification status: "
                f"{chunk['chunk_id']}"
            )

        if metadata.get("pin_number") is None:

            raise ValueError(
                f"Pin number missing: {chunk['chunk_id']}"
            )

    # --------------------------------------------------------
    # Validation 6: Chunk type counts
    # --------------------------------------------------------

    chunk_type_counts = {}

    for chunk in chunks:

        chunk_type = chunk["chunk_type"]

        chunk_type_counts[chunk_type] = (
            chunk_type_counts.get(chunk_type, 0) + 1
        )

    return {

        "schema_version": "1.3",

        "document_id": document_id,

        "document_name": document_key,

        "original_filename": document_name,

        "total_pages": document["total_pages"],

        "total_chunks": len(chunks),

        "chunk_type_counts": chunk_type_counts,

        "chunks": chunks
    }


# ============================================================
# 8. SAVE CHUNKS
# ============================================================

def save_chunks(
    chunk_dataset: dict,
    output_dir="data/processed/chunks",
    document_id: str | None = None
) -> Path:

    output_path = Path(output_dir)

    output_path.mkdir(
        parents=True,
        exist_ok=True
    )

    identifier = (
        document_id
        or chunk_dataset["document_name"]
    )

    json_path = (
        output_path
        / f"{identifier}_chunks.json"
    )

    with json_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            chunk_dataset,
            file,
            indent=4,
            ensure_ascii=False
        )

    return json_path


# ============================================================
# 9. LOCAL TESTING
# ============================================================

if __name__ == "__main__":

    processed_file = Path(
        "data/processed/LM324.json"
    )

    manifest_file = Path(
        "data/visuals/LM324/manifest.json"
    )

    with processed_file.open(
        "r",
        encoding="utf-8"
    ) as file:

        document = json.load(file)

    chunk_dataset = build_document_chunks(
        document,
        str(manifest_file)
    )

    output_path = save_chunks(
        chunk_dataset
    )

    print("\nCHUNKING COMPLETED")
    print("------------------------------")

    print(
        "Document:",
        chunk_dataset["document_name"]
    )

    print(
        "Total pages:",
        chunk_dataset["total_pages"]
    )

    print(
        "Total chunks:",
        chunk_dataset["total_chunks"]
    )

    print(
        "Chunk types:",
        chunk_dataset["chunk_type_counts"]
    )

    print(
        "Saved to:",
        output_path
    )

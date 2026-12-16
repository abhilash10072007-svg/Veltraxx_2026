
from pathlib import Path
import pymupdf


def extract_non_table_words(page, table_bboxes: list) -> list[dict]:
    """
    Extract words outside detected table regions.

    Removes duplicate words using their coordinates and text.
    Retains the original coordinates of every accepted word.
    """

    retained_words = []
    seen = set()

    words = page.get_text("words", sort=True)

    for word in words:
        x0, y0, x1, y1, text = word[:5]

        key = (
            round(x0, 2),
            round(y0, 2),
            round(x1, 2),
            round(y1, 2),
            text
        )

        if key in seen:
            continue

        seen.add(key)

        center_x = (x0 + x1) / 2
        center_y = (y0 + y1) / 2

        inside_table = any(
            bbox[0] <= center_x <= bbox[2]
            and bbox[1] <= center_y <= bbox[3]
            for bbox in table_bboxes
        )

        if inside_table:
            continue

        retained_words.append({
            "text": text,
            "bbox": [x0, y0, x1, y1]
        })

    return retained_words


def build_non_table_text(words: list[dict]) -> str:
    """
    Reconstruct readable text from retained words.

    Words with similar vertical coordinates are grouped
    into the same line.
    """

    lines = []
    current_line = []
    current_y = None

    for word in words:
        x0, y0, x1, y1 = word["bbox"]

        if current_y is None or abs(y0 - current_y) <= 2.5:
            current_line.append(word["text"])

            if current_y is None:
                current_y = y0

        else:
            lines.append(" ".join(current_line))
            current_line = [word["text"]]
            current_y = y0

    if current_line:
        lines.append(" ".join(current_line))

    return "\n".join(lines)


def extract_pdf(pdf_path: str) -> dict:
    """
    Extract page-wise text, tables, and non-table text
    from an arbitrary PDF.

    Table extraction preserves:
    - Original extracted rows
    - Table bounding box
    - Individual cell geometry
    - Original word text and coordinates
    """

    path = Path(pdf_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    pages_data = []

    try:
        document = pymupdf.open(path)

        if document.is_encrypted:
            raise ValueError(
                "This PDF is encrypted or password protected."
            )

        try:
            metadata = document.metadata or {}

            for page_index, page in enumerate(document):
                page_number = page_index + 1

                # 1. Extract original page text.
                page_text = page.get_text("text", sort=True)

                # 2. Extract tables and retain their geometry.
                extracted_tables = []
                table_bboxes = []

                try:
                    table_finder = page.find_tables()

                    for table_index, table in enumerate(
                        table_finder.tables,
                        start=1
                    ):
                        bbox = list(table.bbox)
                        table_bboxes.append(bbox)

                        rows = table.extract()

                        if not rows:
                            continue

                        # Preserve individual cell rectangles.
                        cell_geometry = [
                            list(cell) if cell else None
                            for cell in table.cells
                        ]

                        # Preserve words and their PDF coordinates.
                        table_words = []

                        for word in page.get_text("words"):
                            x0, y0, x1, y1, text = word[:5]

                            center_x = (x0 + x1) / 2
                            center_y = (y0 + y1) / 2

                            if (
                                bbox[0] <= center_x <= bbox[2]
                                and bbox[1] <= center_y <= bbox[3]
                            ):
                                table_words.append({
                                    "text": text,
                                    "bbox": [x0, y0, x1, y1]
                                })

                        extracted_tables.append({
                            "table_index": table_index,
                            "bbox": bbox,
                            "rows": rows,
                            "cell_geometry": cell_geometry,
                            "words": table_words
                        })

                except Exception as table_error:
                    print(
                        f"Table extraction warning on page "
                        f"{page_number}: {table_error}"
                    )

                # 3. Extract words outside detected table regions.
                non_table_words = extract_non_table_words(
                    page,
                    table_bboxes
                )

                # 4. Reconstruct readable non-table text.
                non_table_text = build_non_table_text(
                    non_table_words
                )

                pages_data.append({
                    "page_number": page_number,
                    "text": page_text,
                    "character_count": len(page_text),
                    "non_table_text": non_table_text,
                    "non_table_words": non_table_words,
                    "tables": extracted_tables,
                    "table_count": len(extracted_tables)
                })

        finally:
            document.close()

    except Exception:
        raise

    return {
        "filename": path.name,
        "total_pages": len(pages_data),
        "metadata": metadata,
        "pages": pages_data
    }


from collections import defaultdict
import re


def _word_text(word):
    return str(word.get("text", "")).strip()


def _center(word):
    x0, y0, x1, y1 = word["bbox"]
    return (x0 + x1) / 2, (y0 + y1) / 2


def _inside(cell, x, y, tolerance=0.5):
    if not cell:
        return False

    x0, y0, x1, y1 = cell

    return (
        x0 - tolerance <= x <= x1 + tolerance
        and y0 - tolerance <= y <= y1 + tolerance
    )


def _cell_words(cell, words):
    if not cell:
        return []

    result = [
        word for word in words
        if _inside(cell, *_center(word))
    ]

    result.sort(
        key=lambda word: (
            round(_center(word)[1], 1),
            word["bbox"][0]
        )
    )

    return result


def _join_words(words):
    return " ".join(
        _word_text(word) for word in words
        if _word_text(word)
    ).strip()


def _find_headers(words, bbox):
    header_words = [
        word for word in words
        if bbox[1] <= _center(word)[1] <= bbox[1] + 35
    ]

    positions = {}

    for word in header_words:
        text = _word_text(word).upper()

        if text in {"MIN", "TYP", "MAX", "UNIT"}:
            positions[text] = _center(word)[0]

    if not all(key in positions for key in ("MIN", "TYP", "MAX", "UNIT")):
        return None

    if not (
        positions["MIN"] < positions["TYP"] < positions["MAX"] < positions["UNIT"]
    ):
        return None

    return positions


def _find_rating_bounds(cells, headers, header_y):
    candidates = []

    for cell in cells:
        if not cell:
            continue

        x0, y0, x1, y1 = cell

        if y0 <= header_y + 5:
            continue

        if (
            x0 <= headers["MIN"]
            and x1 >= headers["MAX"]
            and x1 < headers["UNIT"] + 5
            and x1 - x0 > 60
        ):
            candidates.append(cell)

    if not candidates:
        return None

    # The body rating cells share the same horizontal boundaries.
    counts = defaultdict(int)

    for cell in candidates:
        counts[(round(cell[0], 2), round(cell[2], 2))] += 1

    bounds = max(counts, key=counts.get)

    return bounds


def _find_column_edges(cells, bbox, rating_left):
    edges = {round(bbox[0], 2), round(rating_left, 2)}

    for cell in cells:
        if not cell:
            continue

        x0, _, x1, _ = cell

        if bbox[0] < x0 < rating_left:
            edges.add(round(x0, 2))

        if bbox[0] < x1 < rating_left:
            edges.add(round(x1, 2))

    return sorted(edges)


def _find_containing_cell(cells, x, y):
    matches = [
        cell for cell in cells
        if cell and _inside(cell, x, y)
    ]

    if not matches:
        return None

    # Prefer the smallest cell containing this position.
    return min(
        matches,
        key=lambda cell: (
            (cell[2] - cell[0]) * (cell[3] - cell[1])
        )
    )


def _column_text(cells, words, x, y):
    cell = _find_containing_cell(cells, x, y)
    return _join_words(_cell_words(cell, words))


def reconstruct_electrical_table(table):
    """
    Reconstruct electrical-characteristics records using
    PDF cell geometry and word coordinates.

    Does not modify the input table.
    """

    words = table.get("words", [])
    cells = [
        cell for cell in table.get("cell_geometry", [])
        if cell
    ]
    bbox = table.get("bbox")

    failure = {
        "success": False,
        "headers": [],
        "records": []
    }

    if not words or not cells or not bbox:
        return {
            **failure,
            "reason": "Missing words, cell geometry or table bounds"
        }

    headers = _find_headers(words, bbox)

    if not headers:
        return {
            **failure,
            "reason": "Could not identify MIN, TYP, MAX and UNIT headers"
        }

    header_y = min(
        _center(word)[1]
        for word in words
        if _word_text(word).upper() == "MIN"
    )

    rating_bounds = _find_rating_bounds(
        cells, headers, header_y
    )

    if not rating_bounds:
        return {
            **failure,
            "reason": "Could not identify rating-area cell boundaries"
        }

    rating_left, rating_right = rating_bounds

    edges = _find_column_edges(
        cells, bbox, rating_left
    )

    if len(edges) < 4:
        return {
            **failure,
            "reason": "Could not identify parameter and description columns"
        }

    # First column: parameter symbol.
    # Second column: parameter description.
    # Remaining columns before ratings: test conditions.
    parameter_x = (edges[0] + edges[1]) / 2
    description_x = (edges[1] + edges[2]) / 2

    condition_columns = [
        (edges[i] + edges[i + 1]) / 2
        for i in range(2, len(edges) - 1)
    ]

    unit_x = headers["UNIT"]

    # Find actual horizontal rating-row boundaries.
    rating_cells = [
        cell for cell in cells
        if (
            abs(cell[0] - rating_left) <= 1
            and abs(cell[2] - rating_right) <= 1
            and cell[1] > header_y
        )
    ]

    intervals = sorted({
        (round(cell[1], 2), round(cell[3], 2))
        for cell in rating_cells
    })

    if not intervals:
        return {
            **failure,
            "reason": "No rating-row intervals found"
        }

    output = []

    for row_number, (y0, y1) in enumerate(intervals, start=1):
        midpoint = (y0 + y1) / 2

        rating_words = [
            word for word in words
            if (
                y0 <= _center(word)[1] <= y1
                and rating_left <= _center(word)[0] <= rating_right
                and _center(word)[0] < headers["UNIT"]
            )
        ]

        ratings = {
            "MIN": [],
            "TYP": [],
            "MAX": []
        }

        for word in rating_words:
            x, _ = _center(word)

            column = min(
                ("MIN", "TYP", "MAX"),
                key=lambda key: abs(x - headers[key])
            )

            ratings[column].append(word)

        values = {
            key: _join_words(ratings[key])
            for key in ("MIN", "TYP", "MAX")
        }

        # Ignore rows without any actual rating value.
        if not any(values.values()):
            continue

        parameter = _column_text(
            cells, words, parameter_x, midpoint
        )

        description = _column_text(
            cells, words, description_x, midpoint
        )

        conditions = []
        variants = []

        variant_pattern = re.compile(
            r"TL08[\w/-]*|TL081M|TL082M|TL084M|"
            r"DCK and DBV packages|"
            r"All NS and PS packages|All PS and NS packages|"
            r"All TL08xM devices",
            re.IGNORECASE
        )

        for x in condition_columns:
            value = _column_text(
                cells, words, x, midpoint
            )

            if not value:
                continue

            if variant_pattern.search(value):
                if value not in variants:
                    variants.append(value)
            elif value not in conditions:
                conditions.append(value)

        unit = _column_text(
            cells, words, unit_x, midpoint
        )

        if not parameter and not description:
            continue

        record_values = {
            "PARAMETER": parameter,
            "PARAMETER_NAME": description,
            "TEST CONDITIONS": " | ".join(conditions),
            "DEVICE VARIANT": " | ".join(variants),
            "MIN": values["MIN"],
            "TYP": values["TYP"],
            "MAX": values["MAX"],
            "UNIT": unit
        }

        output.append({
            "source_row": row_number,
            "values": record_values,
            "expanded": False,
            "geometry_reconstructed": True
        })

    if not output:
        return {
            **failure,
            "reason": "No rating records could be reconstructed"
        }

    return {
        "success": True,
        "headers": [
            "PARAMETER",
            "PARAMETER_NAME",
            "TEST CONDITIONS",
            "DEVICE VARIANT",
            "MIN",
            "TYP",
            "MAX",
            "UNIT"
        ],
        "records": output,
        "reason": "Reconstructed using PDF cell geometry"
    }

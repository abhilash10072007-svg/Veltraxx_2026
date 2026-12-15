
import json
import re

from pathlib import Path
from statistics import median


HEADING_PATTERN = re.compile(
    r"\bpin\s*(configuration|connections|assignment|description|diagram|out)\b",
    re.IGNORECASE
)

NUMBER_PATTERN = re.compile(r"^\d{1,3}$")


def word_geometry(raw):
    text = str(raw.get("text", "")).strip()
    bbox = raw.get("bbox")

    if not text or not isinstance(bbox, list) or len(bbox) != 4:
        return None

    try:
        x0, y0, x1, y1 = map(float, bbox)
    except (TypeError, ValueError):
        return None

    if x1 <= x0 or y1 <= y0:
        return None

    return {
        "text": text,
        "x": (x0 + x1) / 2,
        "y": (y0 + y1) / 2,
        "x0": x0,
        "x1": x1,
        "y0": y0,
        "y1": y1,
        "height": y1 - y0,
    }


def group_rows(words):
    if not words:
        return []

    tolerance = max(
        2.0,
        median([word["height"] for word in words]) * 0.45
    )

    rows = []

    for word in sorted(words, key=lambda item: item["y"]):
        matching = None

        for row in rows:
            if abs(median([w["y"] for w in row]) - word["y"]) <= tolerance:
                matching = row
                break

        if matching is None:
            rows.append([word])
        else:
            matching.append(word)

    for row in rows:
        row.sort(key=lambda item: item["x"])

    return rows


def detect_diagram_region(rows):
    """
    Find the densest contiguous group of rows containing
    at least two numeric tokens.
    """

    candidates = []

    for row in rows:
        numbers = [
            word for word in row
            if NUMBER_PATTERN.fullmatch(word["text"])
        ]

        if len(numbers) >= 2:
            candidates.append(row)

    if len(candidates) < 3:
        return None

    candidates.sort(
        key=lambda row: median([word["y"] for word in row])
    )

    heights = [
        word["height"]
        for row in candidates
        for word in row
    ]

    gap_limit = max(12.0, median(heights) * 2.5)

    groups = []
    current = [candidates[0]]

    for row in candidates[1:]:
        previous_y = median([w["y"] for w in current[-1]])
        current_y = median([w["y"] for w in row])

        if current_y - previous_y <= gap_limit:
            current.append(row)
        else:
            groups.append(current)
            current = [row]

    groups.append(current)

    best = max(
        groups,
        key=lambda group: (
            len(group),
            sum(
                sum(
                    NUMBER_PATTERN.fullmatch(w["text"]) is not None
                    for w in row
                )
                for row in group
            )
        )
    )

    if len(best) < 3:
        return None

    centers = [
        median([w["y"] for w in row])
        for row in best
    ]

    return min(centers), max(centers)


def cluster_number_columns(rows, y_min, y_max):
    positions = []

    for row in rows:
        row_y = median([w["y"] for w in row])

        if not y_min <= row_y <= y_max:
            continue

        for word in row:
            if NUMBER_PATTERN.fullmatch(word["text"]):
                positions.append(word["x"])

    positions.sort()

    clusters = []

    for x in positions:
        if not clusters or abs(x - median(clusters[-1])) > 3.0:
            clusters.append([x])
        else:
            clusters[-1].append(x)

    return sorted(
        median(cluster)
        for cluster in clusters
        if len(cluster) >= 3
    )


def find_pin_columns(columns):
    """
    Select the two central repeated numeric alignments.

    This is a heuristic for two-sided pin diagrams.
    """

    if len(columns) < 2:
        return None

    if len(columns) == 2:
        return columns[0], columns[1]

    if len(columns) == 3:
        return columns[1], columns[2]

    middle = len(columns) // 2

    return columns[middle - 1], columns[middle]



def label_for_pin(row, pin_word, pin_columns):
    """
    Reconstruct labels on either side of a two-sided pin diagram.

    Left side:
        OUTPUT 1 | 1
        -INPUT 1 | 2

    Right side:
        14 | OUTPUT 4
        13 | -INPUT 4

    Channel suffixes are retained.
    """

    left_column, right_column = pin_columns
    pin_x = pin_word["x"]

    is_left_pin = (
        abs(pin_x - left_column)
        <= abs(pin_x - right_column)
    )

    if is_left_pin:
        candidates = [
            word for word in row
            if word["x"] < pin_x
            and word["x"] >= pin_x - 30
        ]
    else:
        candidates = [
            word for word in row
            if word["x"] > pin_x
            and word["x"] <= pin_x + 45
        ]

    candidates.sort(key=lambda item: item["x"])

    # Ignore the external pin number itself.
    label_parts = []

    for word in candidates:
        text = word["text"].strip()

        if not text:
            continue

        # Exclude pure internal numeric tokens.
        if NUMBER_PATTERN.fullmatch(text):
            # A standalone number can be a channel suffix.
            # Only retain it when it follows a label token.
            if label_parts:
                label_parts.append(text)
            continue

        # Ignore diagram-only electrical symbols and
        # unrelated internal amplifier markings.
        if text in {"–", "+", "−"}:
            if label_parts and label_parts[-1] in {"V", "VCC"}:
                label_parts.append(text)
            elif label_parts:
                label_parts.append(text)
            continue

        label_parts.append(text)

    label = " ".join(label_parts).strip()

    # Join supply symbols.
    label = re.sub(r"\bV\s+\+", "V+", label)
    label = re.sub(r"\bV\s+−", "V-", label)

    return label



def validate_records(records):
    if not records:
        return False, ["No pin records extracted"]

    numbers = sorted(record["pin_number"] for record in records)

    problems = []

    if len(numbers) != len(set(numbers)):
        problems.append("Duplicate pin numbers")

    if any(not record["label"] for record in records):
        problems.append("Missing pin labels")

    if numbers != list(range(1, max(numbers) + 1)):
        problems.append("Incomplete pin number sequence")

    return not problems, problems


def extract_pinout_from_page(page):
    page_text = (
        page.get("non_table_text", "")
        or page.get("text", "")
    )

    if not HEADING_PATTERN.search(page_text):
        return {
            "status": "not_detected",
            "page_number": page.get("page_number"),
            "records": [],
            "problems": [],
        }

    words = [
        item
        for raw in page.get("non_table_words", [])
        if (item := word_geometry(raw)) is not None
    ]

    rows = group_rows(words)
    region = detect_diagram_region(rows)

    if region is None:
        return {
            "status": "needs_verification",
            "page_number": page.get("page_number"),
            "records": [],
            "problems": ["Diagram region not detected"],
        }

    y_min, y_max = region

    columns = cluster_number_columns(rows, y_min, y_max)
    pin_columns = find_pin_columns(columns)

    if pin_columns is None:
        return {
            "status": "needs_verification",
            "page_number": page.get("page_number"),
            "records": [],
            "problems": ["Pin-number columns not detected"],
        }

    records = []

    for row in rows:
        row_y = median([word["y"] for word in row])

        if not y_min <= row_y <= y_max:
            continue

        for word in row:
            if not NUMBER_PATTERN.fullmatch(word["text"]):
                continue

            distances = [
                abs(word["x"] - column)
                for column in pin_columns
            ]

            if min(distances) > 3.0:
                continue

            label = label_for_pin(row, word, pin_columns)

            if not label:
                continue

            records.append({
                "pin_number": int(word["text"]),
                "label": label,
                "page_number": page.get("page_number"),
                "bbox": [
                    word["x0"],
                    word["y0"],
                    word["x1"],
                    word["y1"],
                ],
                "verification": "coordinate_candidate",
            })

    unique = {}

    for record in records:
        unique.setdefault(record["pin_number"], record)

    records = sorted(
        unique.values(),
        key=lambda item: item["pin_number"]
    )

    valid, problems = validate_records(records)

    return {
        "status": "needs_verification",
        "page_number": page.get("page_number"),
        "diagram_region": {
            "y_min": y_min,
            "y_max": y_max,
        },
        "detected_number_columns": columns,
        "selected_pin_columns": list(pin_columns),
        "records": records,
        "problems": problems + (
            ["Structural candidate requires independent visual verification"]
            if valid else []
        ),
    }


def extract_pinouts(document):
    results = []

    for page in document.get("pages", []):
        result = extract_pinout_from_page(page)

        if result["status"] != "not_detected":
            results.append(result)

    return results


if __name__ == "__main__":
    document_id = "50d38ce6-087f-4ea0-aa3f-7d38d8e13d58"

    path = Path(f"data/processed/{document_id}.json")

    if not path.exists():
        raise FileNotFoundError(path)

    document = json.loads(path.read_text(encoding="utf-8"))

    print(json.dumps(
        extract_pinouts(document),
        indent=2,
        ensure_ascii=False
    ))

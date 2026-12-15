
def clean_cell(value):
    """
    Clean whitespace without changing the original source data.
    """
    if value is None:
        return ""

    return " ".join(str(value).split())


def clean_cell_preserve_lines(value):
    """
    Normalize whitespace within each line while preserving
    line boundaries from PDF table cells.
    """
    if value is None:
        return ""

    lines = str(value).splitlines()

    return "\n".join(
        " ".join(line.split())
        for line in lines
        if line.strip()
    )


def make_unique_headers(headers):
    """
    Prevent duplicate column names.
    """
    result = []
    counts = {}

    for header in headers:
        name = header or "unnamed_column"

        counts[name] = counts.get(name, 0) + 1

        if counts[name] > 1:
            name = f"{name}_{counts[name]}"

        result.append(name)

    return result


def detect_header_rows(raw_rows, max_header_rows=3):
    """
    Estimate the number of header rows in an extracted PDF table.

    This is a heuristic, not guaranteed header detection.
    """

    if not raw_rows:
        return {
            "header_rows": 0,
            "confidence": "low",
            "reason": "Empty table."
        }

    if not isinstance(max_header_rows, int) or max_header_rows < 1:
        raise ValueError("max_header_rows must be a positive integer.")

    available_rows = min(max_header_rows, len(raw_rows))

    subheader_keywords = {
        "min", "minimum",
        "max", "maximum",
        "typ", "typical",
        "unit", "units",
        "read", "write",
        "reset", "default",
        "address", "value"
    }

    for candidate in range(2, available_rows + 1):

        upper_rows = raw_rows[:candidate - 1]
        possible_subheader = raw_rows[candidate - 1]

        subheader_values = [
            clean_cell(value).lower()
            for value in possible_subheader
            if clean_cell(value)
        ]

        recognized = sum(
            value in subheader_keywords
            for value in subheader_values
        )

        has_merged_pattern = any(
            any(not clean_cell(value) for value in row)
            for row in upper_rows
        )

        if recognized >= 2 and has_merged_pattern:
            return {
                "header_rows": candidate,
                "confidence": "high",
                "reason": (
                    "Recognized subheader labels and "
                    "possible merged group headers."
                )
            }

    return {
        "header_rows": 1,
        "confidence": "medium",
        "reason": (
            "No recognizable multi-level header pattern. "
            "Assuming the first row is the header."
        )
    }


def normalize_table(
    raw_rows,
    header_rows=1,
    carry_forward_columns=(0, 1),
    continuation_trigger_column=2
):
    """
    Normalize a PDF table while preserving its original rows.

    Parameters:
        raw_rows:
            Original extracted PDF table rows.

        header_rows:
            Integer specifying header count, or "auto".

        carry_forward_columns:
            Columns containing identifiers such as SYMBOL
            and PARAMETER.

        continuation_trigger_column:
            A non-empty cell in this column indicates that
            a row with blank identifiers may be a continuation.

    Returns:
        Dictionary containing headers, records, raw rows
        and header detection information.
    """

    # STEP 1: Handle empty tables.

    if not raw_rows:
        return {
            "headers": [],
            "records": [],
            "raw_rows": raw_rows,
            "header_detection": None
        }

    # STEP 2: Detect or validate header rows.

    header_detection = None

    if header_rows == "auto":
        header_detection = detect_header_rows(raw_rows)
        header_rows = header_detection["header_rows"]

    elif not isinstance(header_rows, int):
        raise ValueError(
            "header_rows must be an integer or 'auto'."
        )

    if header_rows < 1 or header_rows > len(raw_rows):
        raise ValueError("Invalid header_rows value.")

    # STEP 3: Validate column indexes.

    column_count = max(len(row) for row in raw_rows)

    for column in carry_forward_columns:
        if (
            not isinstance(column, int)
            or not 0 <= column < column_count
        ):
            raise ValueError(
                f"Invalid carry-forward column index: {column}"
            )

    if (
        not isinstance(continuation_trigger_column, int)
        or not 0 <= continuation_trigger_column < column_count
    ):
        raise ValueError(
            f"Invalid continuation trigger column: "
            f"{continuation_trigger_column}"
        )

    # STEP 4: Pad rows to maintain consistent column counts.

    padded_rows = [
        list(row) + [None] * (column_count - len(row))
        for row in raw_rows
    ]

    # STEP 5: Combine multi-level headers.

    header_matrix = [
        row.copy()
        for row in padded_rows[:header_rows]
    ]

    # Forward-fill merged group headers in upper header rows.

    for row_index in range(header_rows - 1):

        row = header_matrix[row_index]
        previous_value = None

        for column_index in range(column_count):

            value = clean_cell(row[column_index])

            if value:
                previous_value = value
                continue

            has_next_header = any(
                clean_cell(row[next_index])
                for next_index in range(column_index + 1, column_count)
            )

            has_lower_header = any(
                clean_cell(header_matrix[lower_index][column_index])
                for lower_index in range(row_index + 1, header_rows)
            )

            if previous_value and (has_next_header or has_lower_header):
                row[column_index] = previous_value

    # STEP 6: Construct final column names.

    headers = []

    for column_index in range(column_count):

        parts = []

        for header_row in header_matrix:

            value = clean_cell(header_row[column_index])

            if value and value not in parts:
                parts.append(value)

        headers.append(" ".join(parts))

    headers = make_unique_headers(headers)

    # STEP 7: Process data rows.

    records = []

    previous_identifiers = {
        column: ""
        for column in carry_forward_columns
    }

    for row_index, row in enumerate(
        padded_rows[header_rows:],
        start=header_rows + 1
    ):

        cleaned_row = [
        clean_cell_preserve_lines(value)
        for value in row
    ]

        # Skip completely empty rows.

        if not any(cleaned_row):
            continue

        # Detect possible continuation rows.

        # Detect possible continuation rows.

        trigger_exists = bool(
            cleaned_row[continuation_trigger_column]
        )

# Carry forward each missing identifier independently.

        if trigger_exists:
            for column in carry_forward_columns:
                if not cleaned_row[column] and previous_identifiers[column]:
                    cleaned_row[column] = previous_identifiers[column]

        # Update remembered identifiers.

        for column in carry_forward_columns:
            if cleaned_row[column]:
                previous_identifiers[column] = cleaned_row[column]

        record = {
            headers[i]: cleaned_row[i]
            for i in range(column_count)
        }

        records.append({
            "source_row": row_index,
            "values": record
        })

    # STEP 8: Return normalized data.

    return {
        "headers": headers,
        "records": records,
        "raw_rows": raw_rows,
        "header_detection": header_detection
    }


def split_multiline_values(value):
    """Split a cell into non-empty lines without losing its values."""
    if value is None:
        return []

    return [
        line.strip()
        for line in str(value).splitlines()
        if line.strip()
    ]



def expand_aligned_values(
    record,
    group_column,
    value_column,
    group_field="GROUP"
):
    """
    Expand aligned multiline values while preserving
    the original specification name and source row.
    """
    values = record.get("values", {})

    groups = split_multiline_values(values.get(group_column))
    items = split_multiline_values(values.get(value_column))

    if not items or len(groups) < len(items):
        return None

    groups = groups[-len(items):]

    expanded = []

    for index, (group, item) in enumerate(zip(groups, items)):
        new_values = values.copy()

        for column, original_value in values.items():
            lines = split_multiline_values(original_value)

            if len(lines) == len(items):
                new_values[column] = lines[index]

        new_values[group_field] = group
        new_values[value_column] = item

        expanded.append({
            "source_row": record.get("source_row"),
            "values": new_values,
            "expanded": True
        })

    return expanded

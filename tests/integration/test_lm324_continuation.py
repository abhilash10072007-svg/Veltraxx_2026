
from ingestion.pdf_extractor import extract_pdf
from ingestion.table_normalizer import normalize_table

pdf = extract_pdf("/Users/abhilashr/Downloads/LM324.PDF")

# Get page 3's first table
page3 = pdf["pages"][2]
table = page3["tables"][0]

normalized = normalize_table(
    table["rows"],
    header_rows=2,
    carry_forward_columns=(0, 1),
    continuation_trigger_column=2
)

print("Detected columns:")
print(normalized["headers"])

print("\nChecking continuation rows...")

continuation_count = 0

for record in normalized["records"]:
    source_row = record["source_row"]

    # Retrieve the corresponding original row
    raw_row = table["rows"][source_row - 1]

    symbol = str(raw_row[0] or "").strip()
    parameter = str(raw_row[1] or "").strip()
    test_condition = str(raw_row[2] or "").strip()

    # Find rows with blank identifiers but actual data
    if not symbol and not parameter and test_condition:
        continuation_count += 1

        print("\nOriginal row:", raw_row)
        print("Normalized row:", record["values"])

print("\nTotal continuation rows detected:", continuation_count)

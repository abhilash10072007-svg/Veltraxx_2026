
from ingestion.pdf_extractor import extract_pdf
from ingestion.table_normalizer import normalize_table

# Extract the actual datasheet
pdf = extract_pdf("/Users/abhilashr/Downloads/LM324.PDF")

print("Total pages:", pdf["total_pages"])

# Test every table found in the PDF
for page in pdf["pages"]:
    for table in page["tables"]:

        normalized = normalize_table(
            table["rows"],
            header_rows="auto",
            carry_forward_columns=(),
            continuation_trigger_column=0
        )

        print("\n------------------------------")
        print(f"Page: {page['page_number']}")
        print(f"Table: {table['table_index']}")

        print("Header detection:", normalized["header_detection"])
        print("Detected columns:", normalized["headers"])
        print("Number of records:", len(normalized["records"]))

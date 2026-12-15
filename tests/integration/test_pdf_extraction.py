
from ingestion.pdf_extractor import extract_pdf
import json

PDF_PATH = "/Users/abhilashr/Downloads/LM324.PDF"

result = extract_pdf(PDF_PATH)

print("Filename:", result["filename"])
print("Total pages:", result["total_pages"])

for page in result["pages"]:
    print(f"\n--- PAGE {page['page_number']} ---")

    print("Characters:", page["character_count"])
    print("Tables:", page["table_count"])

    print("\nTEXT:")
    print(page["text"][:1000])

    for table in page["tables"]:
        print(f"\nTABLE {table['table_index']}")
        for row in table["rows"]:
            print(row)

# Save the complete extraction result
with open(
    "data/processed/extraction_result.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(result, file, indent=4, ensure_ascii=False)

print("\nExtraction completed!")

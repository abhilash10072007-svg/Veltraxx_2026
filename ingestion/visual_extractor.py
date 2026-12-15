
from pathlib import Path
import json

import pymupdf


def extract_visuals(
    pdf_path: str,
    output_dir: str = "data/visuals",
    render_scale: float = 2.0
) -> dict:
    """
    Extract embedded images and render every PDF page.

    Embedded images:
        Saved separately with their page and image metadata.

    Page renders:
        Preserve vector diagrams, graphs, pinouts and
        other visual content that may not exist as images.
    """

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    if render_scale <= 0:
        raise ValueError("render_scale must be greater than zero.")

    document_name = pdf_path.stem
    document_output = Path(output_dir) / document_name

    page_render_dir = document_output / "pages"
    embedded_dir = document_output / "embedded"

    page_render_dir.mkdir(parents=True, exist_ok=True)
    embedded_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "filename": pdf_path.name,
        "total_pages": 0,
        "render_scale": render_scale,
        "page_renders": [],
        "embedded_images": []
    }

    document = pymupdf.open(pdf_path)

    try:
        if document.is_encrypted:
            raise ValueError(
                "This PDF is encrypted or password protected."
            )

        manifest["total_pages"] = len(document)

        for page_index, page in enumerate(document):
            page_number = page_index + 1

            # ---------------------------------
            # 1. Render the complete PDF page
            # ---------------------------------

            pixmap = page.get_pixmap(
                matrix=pymupdf.Matrix(
                    render_scale,
                    render_scale
                ),
                alpha=False
            )

            render_filename = f"page_{page_number:03d}.png"
            render_path = page_render_dir / render_filename

            pixmap.save(render_path)

            manifest["page_renders"].append({
                "page_number": page_number,
                "path": str(render_path),
                "width": pixmap.width,
                "height": pixmap.height
            })

            # ---------------------------------
            # 2. Extract embedded images
            # ---------------------------------

            page_images = page.get_images(full=True)

            seen_xrefs = set()

            for image_index, image_info in enumerate(
                page_images,
                start=1
            ):
                xref = image_info[0]

                # Avoid extracting the same image twice
                # when it appears multiple times on a page.
                if xref in seen_xrefs:
                    continue

                seen_xrefs.add(xref)

                image_data = document.extract_image(xref)

                if not image_data:
                    continue

                extension = image_data["ext"]

                image_filename = (
                    f"page_{page_number:03d}_"
                    f"image_{image_index:03d}_"
                    f"xref_{xref}.{extension}"
                )

                image_path = embedded_dir / image_filename

                image_path.write_bytes(
                    image_data["image"]
                )

                # Record every position where this image
                # appears on the page.
                rectangles = page.get_image_rects(xref)

                manifest["embedded_images"].append({
                    "page_number": page_number,
                    "image_index": image_index,
                    "xref": xref,
                    "path": str(image_path),
                    "width": image_data["width"],
                    "height": image_data["height"],
                    "extension": extension,
                    "occurrences": [
                        list(rect)
                        for rect in rectangles
                    ]
                })

    finally:
        document.close()

    # ---------------------------------
    # 3. Save extraction manifest
    # ---------------------------------

    manifest_path = document_output / "manifest.json"

    with manifest_path.open("w", encoding="utf-8") as file:
        json.dump(
            manifest,
            file,
            indent=4,
            ensure_ascii=False
        )

    return manifest


if __name__ == "__main__":
    result = extract_visuals(
        pdf_path="data/uploads/LM324_scanned_test.pdf"
    )

    print("Visual extraction completed!")
    print("PDF:", result["filename"])
    print("Total pages:", result["total_pages"])
    print("Page renders:", len(result["page_renders"]))
    print("Embedded images:", len(result["embedded_images"]))

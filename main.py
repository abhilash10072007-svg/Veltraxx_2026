
from fastapi import FastAPI, UploadFile, File, HTTPException
from pathlib import Path
from pydantic import BaseModel, Field

import hashlib
import shutil
import uuid

from ingestion.document_processor import (
    process_document,
    save_processed_document,
    get_processing_statistics
)

from ingestion.visual_extractor import extract_visuals

from ingestion.chunker import (
    build_document_chunks,
    save_chunks
)

from ingestion.vector_store import build_vector_store

from ingestion.answer_generator import generate_answer

from ingestion.document_registry import (
    register_document,
    find_document_by_hash,
    list_documents,
    get_document,
    update_document,
    remove_document
)


# ============================================================
# APPLICATION
# ============================================================

app = FastAPI(
    title="Veltraxx Offline Datasheet Assistant",
    description="Offline Edge SLM and RAG Assistant for Datasheets",
    version="2.2.0"
)


# ============================================================
# STORAGE CONFIGURATION
# ============================================================

BASE_DIR = Path("data")

UPLOAD_DIR = BASE_DIR / "uploads"
PROCESSED_DIR = BASE_DIR / "processed"
VISUAL_DIR = BASE_DIR / "visuals"

CHUNK_DIR = PROCESSED_DIR / "chunks"
VECTOR_DIR = PROCESSED_DIR / "vector_store"

for directory in [
    UPLOAD_DIR,
    PROCESSED_DIR,
    VISUAL_DIR,
    CHUNK_DIR,
    VECTOR_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)


MAX_FILE_SIZE = 50 * 1024 * 1024


# ============================================================
# REQUEST MODELS
# ============================================================

class QueryRequest(BaseModel):

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Question about the uploaded datasheets"
    )


# ============================================================
# HOME
# ============================================================

@app.get("/")
def home():

    return {
        "message": "Veltraxx AI Assistant is running!",
        "status": "online",
        "version": app.version
    }


# ============================================================
# HEALTH
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "application": "Veltraxx",
        "version": app.version
    }


# ============================================================
# QUERY DATASHEET
# ============================================================

@app.post("/query")
def query_datasheet(request: QueryRequest):

    question = request.question.strip()

    if not question:

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    try:

        result = generate_answer(question)

        return {
            "status": "success",

            "question": result.get(
                "question",
                question
            ),

            "intent": result.get(
                "intent",
                "general"
            ),

            "answer": result.get(
                "answer",
                "NOT FOUND IN PROVIDED DATASHEET"
            ),

            "sources": result.get(
                "sources",
                []
            ),

            "verification_required": result.get(
                "verification_required",
                False
            ),

            "candidate_count": result.get(
                "candidate_count",
                0
            )
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Question processing failed: {str(error)}"
        )


# ============================================================
# LIST ALL DOCUMENTS
# ============================================================

@app.get("/documents")
def get_all_documents():

    documents = list_documents()

    return {
        "total_documents": len(documents),
        "documents": documents
    }


# ============================================================
# GET DOCUMENT DETAILS
# ============================================================

@app.get("/documents/{document_id}")
def get_document_details(document_id: str):

    try:

        uuid.UUID(document_id)

    except ValueError:

        raise HTTPException(
            status_code=400,
            detail="Invalid document ID."
        )

    document = get_document(document_id)

    if document is None:

        raise HTTPException(
            status_code=404,
            detail="Document not found."
        )

    return document


# ============================================================
# DELETE DOCUMENT
# ============================================================

@app.delete("/documents/{document_id}")
def delete_document(document_id: str):

    try:

        uuid.UUID(document_id)

    except ValueError:

        raise HTTPException(
            status_code=400,
            detail="Invalid document ID."
        )

    document = get_document(document_id)

    if document is None:

        raise HTTPException(
            status_code=404,
            detail="Document not found."
        )

    if document.get("status") in {
        "processing",
        "deleting"
    }:

        raise HTTPException(
            status_code=409,
            detail="Document is currently being processed."
        )

    try:

        update_document(
            document_id,
            status="deleting",
            error=None
        )

        # Only delete paths derived from validated UUID.

        files_to_delete = [
            UPLOAD_DIR / f"{document_id}.pdf",
            PROCESSED_DIR / f"{document_id}.json",
            CHUNK_DIR / f"{document_id}_chunks.json"
        ]

        directories_to_delete = [
            VISUAL_DIR / document_id,
            VECTOR_DIR / document_id
        ]

        deleted_files = []

        for path in files_to_delete:

            if path.is_file():

                path.unlink()

                deleted_files.append(str(path))

        deleted_directories = []

        for path in directories_to_delete:

            if path.is_dir():

                shutil.rmtree(path)

                deleted_directories.append(str(path))

        remove_document(document_id)

        return {
            "message": "Document deleted successfully.",

            "document_id": document_id,

            "deleted_files": deleted_files,

            "deleted_directories": deleted_directories
        }

    except Exception as error:

        try:

            update_document(
                document_id,
                status="delete_failed",
                error=str(error)
            )

        except Exception:
            pass

        raise HTTPException(
            status_code=500,
            detail=f"Document deletion failed: {str(error)}"
        )


# ============================================================
# PDF UPLOAD
# ============================================================

@app.post("/documents/upload")
async def upload_pdf(file: UploadFile = File(...)):

    document_id = None
    file_path = None
    registered = False

    try:

        # 1. Validate filename

        if (
            not file.filename
            or Path(file.filename).suffix.lower() != ".pdf"
        ):

            raise HTTPException(
                status_code=400,
                detail="Only PDF files are accepted."
            )

        original_filename = Path(file.filename).name

        # 2. Read uploaded PDF

        content = await file.read()

        if not content:

            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        # 3. Validate size

        if len(content) > MAX_FILE_SIZE:

            raise HTTPException(
                status_code=413,
                detail="PDF exceeds the 50 MB limit."
            )

        # 4. Validate PDF signature

        if not content.startswith(b"%PDF-"):

            raise HTTPException(
                status_code=400,
                detail="Invalid PDF file."
            )

        # 5. Calculate SHA-256

        sha256 = hashlib.sha256(content).hexdigest()

        # 6. Duplicate detection

        existing_document = find_document_by_hash(sha256)

        if existing_document:

            raise HTTPException(
                status_code=409,
                detail={
                    "message": "This PDF has already been uploaded.",

                    "existing_document_id": (
                        existing_document["document_id"]
                    ),

                    "existing_filename": (
                        existing_document["original_filename"]
                    )
                }
            )

        # 7. Generate document identity

        document_id = str(uuid.uuid4())

        stored_filename = f"{document_id}.pdf"

        file_path = UPLOAD_DIR / stored_filename

        # 8. Save PDF

        file_path.write_bytes(content)

        # 9. Register document

        register_document(
            document_id=document_id,
            original_filename=original_filename,
            stored_filename=stored_filename,
            sha256=sha256,
            pdf_path=file_path
        )

        registered = True

        update_document(
            document_id,
            status="processing"
        )

        # 10. Extract PDF content

        document = process_document(str(file_path))

        document["document_id"] = document_id

        document["original_filename"] = original_filename

        document["content_hash"] = sha256

        document["filename"] = original_filename

        # 11. Save processed JSON

        processed_path = save_processed_document(
            document,
            output_dir=PROCESSED_DIR,
            document_id=document_id
        )

        # 12. Extract visuals

        visual_result = extract_visuals(
            pdf_path=str(file_path),
            output_dir=str(VISUAL_DIR),
            render_scale=2.0
        )

        manifest_path = (
            VISUAL_DIR / document_id / "manifest.json"
        )

        # 13. Build chunks

        chunk_dataset = build_document_chunks(
            document,
            str(manifest_path),
            document_id=document_id
        )

        chunk_path = save_chunks(
            chunk_dataset,
            output_dir=str(CHUNK_DIR),
            document_id=document_id
        )

        # 14. Generate FAISS index

        build_vector_store(str(chunk_path))

        vector_store_path = VECTOR_DIR / document_id

        if not (vector_store_path / "index.faiss").exists():

            raise RuntimeError(
                "FAISS index was not created."
            )

        if not (vector_store_path / "metadata.json").exists():

            raise RuntimeError(
                "FAISS metadata was not created."
            )

        # 15. Processing statistics

        statistics = get_processing_statistics(document)

        # 16. Update registry

        update_document(
            document_id,

            processed_path=str(processed_path),

            chunks_path=str(chunk_path),

            visual_manifest_path=str(manifest_path),

            vector_store_path=str(vector_store_path),

            total_pages=document["total_pages"],

            chunk_count=chunk_dataset["total_chunks"],

            status="ready",

            error=None
        )

        # 17. Return upload result

        return {

            "message": (
                "PDF uploaded, processed and indexed successfully"
            ),

            "document_id": document_id,

            "filename": original_filename,

            "sha256": sha256,

            "file_size_bytes": len(content),

            "status": "ready",

            "processing": statistics,

            "visual_extraction": {

                "total_page_renders": len(
                    visual_result["page_renders"]
                ),

                "total_embedded_images": len(
                    visual_result["embedded_images"]
                ),

                "render_scale": visual_result["render_scale"],

                "manifest_path": str(manifest_path)
            },

            "chunking": {

                "total_chunks": chunk_dataset["total_chunks"],

                "chunk_type_counts": (
                    chunk_dataset["chunk_type_counts"]
                ),

                "chunks_path": str(chunk_path)
            },

            "vector_index": {

                "status": "created",

                "path": str(vector_store_path)
            },

            "processed_json": str(processed_path)
        }

    except HTTPException:

        raise

    except Exception as error:

        if document_id:

            if registered:

                remove_document(document_id)

            cleanup_files = [

                UPLOAD_DIR / f"{document_id}.pdf",

                PROCESSED_DIR / f"{document_id}.json",

                CHUNK_DIR / f"{document_id}_chunks.json"
            ]

            for path in cleanup_files:

                path.unlink(missing_ok=True)

            cleanup_directories = [

                VISUAL_DIR / document_id,

                VECTOR_DIR / document_id
            ]

            for directory in cleanup_directories:

                shutil.rmtree(
                    directory,
                    ignore_errors=True
                )

        raise HTTPException(
            status_code=422,
            detail=f"PDF processing failed: {str(error)}"
        )

    finally:

        await file.close()

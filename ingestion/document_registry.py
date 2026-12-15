
import json
import threading
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

REGISTRY_PATH = Path("data/registry/documents.json")

_LOCK = threading.RLock()


def _timestamp():
    return datetime.now(timezone.utc).isoformat()


def _load_registry():
    if not REGISTRY_PATH.exists():
        return {"version": 1, "documents": {}}

    try:
        with REGISTRY_PATH.open("r", encoding="utf-8") as file:
            registry = json.load(file)
    except (json.JSONDecodeError, OSError) as exc:
        raise RuntimeError(
            f"Could not read document registry: {exc}"
        ) from exc

    if not isinstance(registry, dict):
        raise RuntimeError("Invalid document registry format.")

    if not isinstance(registry.get("documents"), dict):
        raise RuntimeError("Registry documents must be a dictionary.")

    return registry


def _save_registry(registry):
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = REGISTRY_PATH.with_suffix(".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(registry, file, indent=2, ensure_ascii=False)
        file.flush()

    temporary_path.replace(REGISTRY_PATH)


def list_documents():
    with _LOCK:
        registry = _load_registry()

        return [
            deepcopy(document)
            for document in registry["documents"].values()
        ]


def get_document(document_id):
    with _LOCK:
        registry = _load_registry()
        document = registry["documents"].get(document_id)

        return deepcopy(document) if document else None


def find_document_by_hash(sha256):
    with _LOCK:
        registry = _load_registry()

        for document in registry["documents"].values():
            if document.get("sha256") == sha256:
                return deepcopy(document)

        return None


def register_document(
    document_id,
    original_filename,
    stored_filename,
    sha256,
    pdf_path
):
    if not document_id:
        raise ValueError("document_id is required.")

    if not original_filename:
        raise ValueError("original_filename is required.")

    if not sha256:
        raise ValueError("sha256 is required.")

    with _LOCK:
        registry = _load_registry()

        if document_id in registry["documents"]:
            raise ValueError(
                f"Document ID already exists: {document_id}"
            )

        for existing in registry["documents"].values():
            if existing.get("sha256") == sha256:
                raise ValueError(
                    "This PDF has already been registered as "
                    f"{existing['document_id']}."
                )

        document = {
            "document_id": document_id,
            "original_filename": original_filename,
            "stored_filename": stored_filename,
            "sha256": sha256,
            "pdf_path": str(pdf_path),
            "processed_path": None,
            "chunks_path": None,
            "visual_manifest_path": None,
            "vector_store_path": None,
            "total_pages": 0,
            "chunk_count": 0,
            "status": "uploaded",
            "error": None,
            "created_at": _timestamp(),
            "updated_at": _timestamp()
        }

        registry["documents"][document_id] = document
        _save_registry(registry)

        return deepcopy(document)


def update_document(document_id, **updates):
    allowed_fields = {
        "processed_path",
        "chunks_path",
        "visual_manifest_path",
        "vector_store_path",
        "total_pages",
        "chunk_count",
        "status",
        "error"
    }

    invalid_fields = set(updates) - allowed_fields

    if invalid_fields:
        raise ValueError(
            f"Unsupported registry fields: {sorted(invalid_fields)}"
        )

    with _LOCK:
        registry = _load_registry()
        document = registry["documents"].get(document_id)

        if document is None:
            raise KeyError(f"Unknown document ID: {document_id}")

        document.update(updates)
        document["updated_at"] = _timestamp()

        _save_registry(registry)

        return deepcopy(document)


def remove_document(document_id):
    with _LOCK:
        registry = _load_registry()

        document = registry["documents"].pop(document_id, None)

        if document is None:
            return None

        _save_registry(registry)

        return deepcopy(document)

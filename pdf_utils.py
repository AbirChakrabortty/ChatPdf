"""PDF validation and isolated vector-store lifecycle."""
from hashlib import sha256
from uuid import uuid4

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_PAGES = 300
MAX_TEXT_CHARS = 2_000_000


class PdfValidationError(ValueError):
    """Safe, actionable validation error for display to the user."""


def validate_upload(data):
    if not data:
        raise PdfValidationError("The file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise PdfValidationError("Choose a PDF no larger than 25 MB.")
    if b"%PDF-" not in data[:1024]:
        raise PdfValidationError("This file does not appear to be a PDF.")


def pdf_id(data):
    return sha256(data).hexdigest()


def validate_pages(pages):
    if not pages:
        raise PdfValidationError("No pages could be read.")
    if len(pages) > MAX_PAGES:
        raise PdfValidationError("Choose a PDF with at most 300 pages.")
    total = sum(len(page.page_content.strip()) for page in pages)
    if not total:
        raise PdfValidationError("No selectable text found. Scanned PDFs require OCR first.")
    if total > MAX_TEXT_CHARS:
        raise PdfValidationError("This document contains too much text. Split it into smaller PDFs.")


def build_vector_store(chunks, embeddings):
    """Never use the default collection, even for identical files."""
    from langchain_chroma import Chroma

    if not chunks:
        raise PdfValidationError("No usable text chunks were created.")
    store = Chroma(
        collection_name="chatpdf_" + uuid4().hex,
        embedding_function=embeddings,
    )
    try:
        store.add_documents(chunks)
    except Exception:
        try:
            store.delete_collection()
        except Exception:
            pass
        raise
    return store


def clear_document(state):
    """Detach the current store before deletion, even if cleanup fails."""
    old = state.get("vector_store")
    state.update(vector_store=None, pdf_id=None, pdf_name=None,
                 num_pages=0, num_chunks=0, chat_history=[])
    if old is not None:
        old.delete_collection()

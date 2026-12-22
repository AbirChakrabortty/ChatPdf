import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import sys

from pdf_utils import (MAX_UPLOAD_BYTES, MAX_PAGES, MAX_TEXT_CHARS,
                       PdfValidationError, build_vector_store, clear_document,
                       pdf_id, validate_pages, validate_upload)


class PdfTests(unittest.TestCase):
    def test_header_and_size(self):
        validate_upload(b"%PDF-1.7\n")
        for data in (b"", b"not a PDF", b"%PDF-" + b"x" * MAX_UPLOAD_BYTES):
            with self.subTest(size=len(data)), self.assertRaises(PdfValidationError):
                validate_upload(data)

    def test_hash(self):
        self.assertEqual(pdf_id(b"a"), pdf_id(b"a"))
        self.assertNotEqual(pdf_id(b"a"), pdf_id(b"b"))

    def test_pages(self):
        page = lambda text: SimpleNamespace(page_content=text)
        validate_pages([page("test")])
        for pages in ([], [page(" ")], [page("x")] * (MAX_PAGES + 1),
                      [page("x" * (MAX_TEXT_CHARS + 1))]):
            with self.assertRaises(PdfValidationError):
                validate_pages(pages)

    def test_collection_names_unique(self):
        chroma = Mock()
        with patch.dict(sys.modules, {"langchain_chroma": SimpleNamespace(Chroma=chroma)}):
            build_vector_store(["a"], object())
            build_vector_store(["b"], object())
        names = [call.kwargs["collection_name"] for call in chroma.call_args_list]
        self.assertNotEqual(*names)
        self.assertTrue(all(name.startswith("chatpdf_") for name in names))

    def test_failed_index_is_deleted(self):
        chroma = Mock()
        chroma.return_value.add_documents.side_effect = RuntimeError("failed")
        with patch.dict(sys.modules, {"langchain_chroma": SimpleNamespace(Chroma=chroma)}):
            with self.assertRaises(RuntimeError):
                build_vector_store(["a"], object())
        chroma.return_value.delete_collection.assert_called_once()

    def test_reset_detaches_even_if_cleanup_fails(self):
        store = Mock()
        store.delete_collection.side_effect = RuntimeError("failed")
        state = {"vector_store": store, "pdf_id": "old", "chat_history": ["old"]}
        with self.assertRaises(RuntimeError):
            clear_document(state)
        self.assertIsNone(state["vector_store"])
        self.assertIsNone(state["pdf_id"])
        self.assertEqual(state["chat_history"], [])

    def test_reset_deletes_current_index(self):
        store = Mock()
        state = {"vector_store": store}
        clear_document(state)
        store.delete_collection.assert_called_once()
        self.assertIsNone(state["vector_store"])


if __name__ == "__main__":
    unittest.main()

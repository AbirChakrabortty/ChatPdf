"""Optional integration check without a model download or API key."""
import importlib.util
import unittest

from pdf_utils import build_vector_store, clear_document


@unittest.skipUnless(importlib.util.find_spec("langchain_chroma"),
                     "Install requirements.txt to run the Chroma integration test")
class ChromaIsolationTests(unittest.TestCase):
    def test_two_real_collections_are_independent(self):
        from langchain_core.documents import Document
        from langchain_core.embeddings import Embeddings

        class FixedEmbeddings(Embeddings):
            def embed_documents(self, texts):
                return [[1.0, 0.0] for _ in texts]

            def embed_query(self, text):
                return [1.0, 0.0]

        a = b = None
        try:
            a = build_vector_store([Document(page_content="alpha")], FixedEmbeddings())
            b = build_vector_store([Document(page_content="beta")], FixedEmbeddings())
            self.assertEqual([d.page_content for d in a.similarity_search("query")], ["alpha"])
            self.assertEqual([d.page_content for d in b.similarity_search("query")], ["beta"])
            clear_document({"vector_store": a})
            a = None
            self.assertEqual([d.page_content for d in b.similarity_search("query")], ["beta"])
        finally:
            for store in (a, b):
                if store is not None:
                    store.delete_collection()

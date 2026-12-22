"""Exercise the actual Streamlit PDF/RAG flow with offline model substitutes."""
import importlib.util
import io
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def create_pdf(text=None, encrypted=False):
    """Generate an original one-page PDF with selectable text or a blank page."""
    from pypdf import PdfWriter
    from pypdf.generic import (DecodedStreamObject, DictionaryObject, NameObject)

    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=200)
    if text is not None:
        font = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        })
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
        })
        contents = DecodedStreamObject()
        contents.set_data(f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode("ascii"))
        page[NameObject("/Contents")] = writer._add_object(contents)
    if encrypted:
        writer.encrypt("test-password")
    result = io.BytesIO()
    writer.write(result)
    return result.getvalue()


@unittest.skipUnless(importlib.util.find_spec("streamlit"),
                     "Install requirements.txt for application integration tests")
class ApplicationPipelineTests(unittest.TestCase):
    def test_upload_question_replacement_failure_and_clear(self):
        import streamlit as st
        from streamlit.testing.v1 import AppTest
        from langchain_core.embeddings import Embeddings
        from langchain_core.runnables import RunnableLambda

        class DeterministicEmbeddings(Embeddings):
            def embed_documents(self, texts):
                return [[1.0, 0.0] for _ in texts]

            def embed_query(self, text):
                return [1.0, 0.0]

        # The real PDF extractor, splitter, Chroma store and retrieval chain run.
        # Only browser upload input, embeddings, and external Groq generation
        # are substituted; no credentials or remote requests are needed.
        prompts = []

        def answer(prompt):
            messages = prompt.to_messages()
            prompts.append(messages[0].content)
            if "Atlas" in messages[0].content:
                return "Atlas"
            if "Borealis" in messages[0].content:
                return "Borealis"
            return "I don't know based on the provided document."

        def uploaded(name, data):
            return SimpleNamespace(name=name, getvalue=lambda: data)

        app = Path(__file__).resolve().parents[1] / "app.py"
        current = [uploaded("first.pdf", create_pdf("The project code is Atlas."))]
        st.cache_resource.clear()
        with (
            patch.dict(os.environ, {"GROQ_API_KEY": "offline-test-placeholder"}),
            patch("streamlit.file_uploader", side_effect=lambda *a, **k: current[0]),
            patch("langchain_huggingface.HuggingFaceEmbeddings",
                  return_value=DeterministicEmbeddings()),
            patch("langchain_groq.ChatGroq", return_value=RunnableLambda(answer)),
        ):
            test = AppTest.from_file(str(app), default_timeout=60)
            try:
                test.run()
                self.assertEqual(len(test.exception), 0)
                self.assertEqual(test.session_state["num_pages"], 1)
                self.assertGreater(test.session_state["num_chunks"], 0)
                self.assertFalse(test.chat_input[0].disabled)
                first_id = test.session_state["pdf_id"]

                test.chat_input[0].set_value("What is the project code?").run()
                self.assertEqual(len(test.exception), 0)
                history = test.session_state["chat_history"]
                self.assertEqual(history[-1]["content"], "Atlas")
                self.assertTrue(any("Atlas" in s["text"] for s in history[-1]["sources"]))
                self.assertEqual(history[-1]["sources"][0]["page"], 0)
                test.run()
                self.assertEqual(test.session_state["chat_history"][-1]["sources"], history[-1]["sources"])

                current[0] = uploaded("second.pdf", create_pdf("The project code is Borealis."))
                test.run()
                self.assertEqual(test.session_state["chat_history"], [])
                self.assertNotEqual(test.session_state["pdf_id"], first_id)
                test.chat_input[0].set_value("What is the project code?").run()
                history = test.session_state["chat_history"]
                self.assertEqual(history[-1]["content"], "Borealis")
                self.assertIn("Borealis", prompts[-1])
                self.assertNotIn("Atlas", prompts[-1])

                # Provider failure is reported without writing a false answer to history.
                with patch("langchain_groq.ChatGroq", side_effect=RuntimeError("test outage")):
                    test.chat_input[0].set_value("Ask again").run()
                self.assertTrue(any("Unable to answer" in e.value for e in test.error))
                self.assertEqual(len(test.session_state["chat_history"]), 2)

                # Failed upload must not leave the previous document accessible.
                for name, data, expected in (
                    ("invalid.pdf", b"not a PDF", "does not appear to be a PDF"),
                    ("blank.pdf", create_pdf(), "No selectable text"),
                    ("locked.pdf", create_pdf("Test locked PDF.", encrypted=True), "Unable to process"),
                ):
                    current[0] = uploaded(name, data)
                    test.run()
                    self.assertEqual(len(test.exception), 0)
                    self.assertTrue(any(expected in e.value for e in test.error), name)
                    self.assertIsNone(test.session_state["vector_store"])
                    self.assertTrue(test.chat_input[0].disabled)
                    self.assertEqual(test.session_state["chat_history"], [])

                current[0] = uploaded("third.pdf", create_pdf("The project code is Atlas."))
                test.run()
                self.assertFalse(test.chat_input[0].disabled)
                current[0] = None
                test.run()
                self.assertIsNone(test.session_state["vector_store"])
                self.assertEqual(test.session_state["chat_history"], [])
                self.assertTrue(test.chat_input[0].disabled)

                current[0] = uploaded("fourth.pdf", create_pdf("The project code is Borealis."))
                test.run()
                self.assertFalse(test.chat_input[0].disabled)
                current[0] = None
                test.button[0].click().run()
                self.assertIsNone(test.session_state["vector_store"])
                self.assertEqual(test.session_state["chat_history"], [])
                self.assertEqual(test.session_state["upload_generation"], 1)
                self.assertEqual(len(test.exception), 0)
            finally:
                current[0] = None
                test.run()
                st.cache_resource.clear()

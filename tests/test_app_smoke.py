"""Verify that the app renders without contacting any model service."""
import importlib.util
import os
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("streamlit"),
                     "Install requirements.txt to run the Streamlit smoke test")
class StreamlitSmokeTests(unittest.TestCase):
    def test_starts_without_api_key_or_model_download(self):
        from streamlit.testing.v1 import AppTest

        app = Path(__file__).resolve().parents[1] / "app.py"
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}):
            test = AppTest.from_file(str(app), default_timeout=30).run()
        self.assertEqual(len(test.exception), 0)
        self.assertIn("ChatPDF", test.title[0].value)
        self.assertTrue(any("GROQ_API_KEY" in warning.value for warning in test.warning))
        self.assertTrue(test.chat_input[0].disabled)

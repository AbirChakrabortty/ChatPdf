import contextlib
import io
import unittest

from evaluate import HERE, load_csv, score, RANK


class EvaluationTests(unittest.TestCase):
    def test_published_arithmetic(self):
        rows = load_csv(HERE / "ChatPDF_Live_Results.csv")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            score(rows)
        for expected in ("19/20 (95.0%)", "15/20 (75.0%)", "24/25 (96.0%)"):
            self.assertIn(expected, output.getvalue())

    def test_invalid_rank_rejected(self):
        rows = load_csv(HERE / "ChatPDF_Live_Results.csv")
        rows[0][RANK] = "9"
        with self.assertRaises(ValueError):
            score(rows)

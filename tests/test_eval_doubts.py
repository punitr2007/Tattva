"""Scoring for the passage-level doubt test set."""

import sys
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "scripts"))


def hit(text, verse=""):
    return {"verse_text": verse, "commentary": text}


class ScoreTest(unittest.TestCase):
    def setUp(self):
        import eval_doubts

        self.m = eval_doubts

    def test_rank_is_first_hit_containing_evidence_ignoring_line_wraps(self):
        hits = [hit("कुछ और"), hit("मन का सिमटाव\nहोने से ऊर्ध्वगति होती है।")]
        self.assertEqual(self.m.first_rank(hits, ["सिमटाव होने से ऊर्ध्वगति"]), 2)

    def test_no_rank_when_no_hit_contains_evidence(self):
        self.assertIsNone(self.m.first_rank([hit("कुछ और")], ["सिमटाव"]))

    def test_scores_retrieval_snippet_visibility_and_refusal(self):
        rows = [
            {"answerable": True, "query": "near", "evidence": ["answer"]},
            {"answerable": True, "query": "buried", "evidence": ["answer"]},
            {"answerable": False, "query": "off", "evidence": []},
            {"answerable": False, "query": "noisy", "evidence": []},
        ]
        results = {
            "near": [hit("answer")],
            "buried": [hit("x" * 50), hit("y" * 50 + " answer")],
            "off": [],
            "noisy": [hit("z")],
        }
        s = self.m.score(rows, results.__getitem__, snippet_chars=20)
        self.assertEqual(s["n"], 2)
        self.assertEqual(s["hit@5"], 1.0)
        self.assertEqual(s["mrr@10"], 0.75)
        self.assertEqual(s["llm_sees@5"], 0.5)
        self.assertEqual(s["refused_unanswerable"], 0.5)
        self.assertEqual(s["refused_answerable"], 0.0)

    def test_evidence_missing_from_corpus_is_reported(self):
        rows = [{"id": "a1", "evidence": ["present"]}, {"id": "a2", "evidence": ["gone"]}]
        self.assertEqual(self.m.stale_ids(rows, ["this is  present here"]), ["a2"])


if __name__ == "__main__":
    unittest.main()

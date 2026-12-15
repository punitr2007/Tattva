"""Passages are split at sentence ends into pieces small enough to embed."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class SplitTest(unittest.TestCase):
    def setUp(self):
        from server import chunking

        self.c = chunking

    def test_packs_whole_sentences_and_loses_no_text(self):
        text = "पहला वाक्य यहाँ है। दूसरा वाक्य\nयहाँ है। तीसरा? Fourth one. अन्त॥"
        chunks = self.c.split(text, max_chars=40)
        self.assertEqual(" ".join(chunks), " ".join(text.split()))
        self.assertTrue(all(len(x) <= 40 for x in chunks), chunks)
        self.assertTrue(all(x.endswith(("।", "?", ".", "॥")) for x in chunks), chunks)

    def test_sentence_longer_than_limit_is_split_between_words(self):
        chunks = self.c.split("शब्द " * 30, max_chars=23)
        self.assertEqual(" ".join(chunks), ("शब्द " * 30).strip())
        self.assertTrue(all(len(x) <= 23 for x in chunks), chunks)

    def test_empty_text_has_no_chunks(self):
        self.assertEqual(self.c.split("  \n ", max_chars=40), [])

    def test_window_grows_around_the_match_within_budget(self):
        chunks = ["a" * 10, "b" * 10, "c" * 10, "d" * 10]
        self.assertEqual(self.c.window(chunks, 1, budget=10), "b" * 10)
        self.assertEqual(self.c.window(chunks, 1, budget=21), "b" * 10 + " " + "c" * 10)
        self.assertEqual(self.c.window(chunks, 1, budget=32), " ".join(chunks[:3]))
        self.assertEqual(self.c.window(chunks, 3, budget=21), " ".join(chunks[2:]))


if __name__ == "__main__":
    unittest.main()

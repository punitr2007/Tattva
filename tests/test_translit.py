"""Romanized Hindi queries are converted to words that exist in the corpus."""

import sqlite3
import sys
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

CORPUS = [
    "मन को शांति कैसे मिलेगी। मिलेगी शब्द का ध्यान करो, ज्ञान समझना ज़रूरी है।",
    "मन मन मन मान परमात्मा ईश्वर संतमत सुरत योग इस संसार में दुःख सम्बन्ध।",
    "शांति शब्द ध्यान ज्ञान समझना ज़रूरी परमात्मा ईश्वर संतमत सुरत योग इस संसार दुःख सम्बन्ध।",
    "शांति शब्द ध्यान ज्ञान समझना ज़रूरी परमात्मा ईश्वर संतमत सुरत योग इस संसार दुःख सम्बन्ध मान।",
    "कहते पहले समुद्र मंत्र अच्छे बढ़ें थोड़ा सा शक। कहते पहले समुद्र मंत्र अच्छे बढ़ें थोड़ा सा शक।",
    "सक सक सक सक समुद्रा समुद्रा",
]


class TranslitTest(unittest.TestCase):
    def setUp(self):
        from server import translit

        self.t = translit
        self.conn = sqlite3.connect(":memory:")
        self.addCleanup(self.conn.close)
        translit.build_table(self.conn, CORPUS)

    def convert(self, query):
        return self.t.transliterate(self.conn, query)[0]

    def test_converts_a_whole_question(self):
        self.assertEqual(self.convert("mann ko shanti kaise milegi?"), "मन को शांति कैसे मिलेगी")

    def test_accepts_common_spelling_variants(self):
        for typed, word in [
            ("shabd", "शब्द"), ("shabda", "शब्द"), ("sabd", "शब्द"),
            ("dhyaan", "ध्यान"), ("dhyan", "ध्यान"), ("gyan", "ज्ञान"),
            ("paramatma", "परमात्मा"), ("parmatma", "परमात्मा"),
            ("ishwar", "ईश्वर"), ("ishvar", "ईश्वर"), ("santmat", "संतमत"),
            ("samajhna", "समझना"), ("zaroori", "ज़रूरी"), ("jaruri", "ज़रूरी"),
            ("dukh", "दुःख"), ("sambandh", "सम्बन्ध"), ("sansaar", "संसार"),
        ]:
            self.assertEqual(self.convert(f"{typed} kya hai"), f"{word} क्या है", typed)

    def test_vowel_and_cluster_spellings_people_use(self):
        for typed, word in [
            ("kehte", "कहते"), ("pehle", "पहले"), ("samudra", "समुद्र"), ("mantra", "मंत्र"),
            ("mantr", "मंत्र"), ("achhe", "अच्छे"), ("acche", "अच्छे"), ("badhein", "बढ़ें"),
            ("shak", "शक"), ("sak", "सक"),
        ]:
            self.assertEqual(self.convert(f"{typed} kya hai"), f"{word} क्या है", typed)
        self.assertEqual(self.convert("thoda sa kya hai"), "थोड़ा सा क्या है")

    def test_long_vowel_spelling_picks_the_matching_word(self):
        self.assertEqual(self.convert("man kya hai"), "मन क्या है")
        self.assertEqual(self.convert("maan kya hai"), "मान क्या है")

    def test_words_without_hindi_markers_convert_only_if_all_are_known(self):
        self.assertEqual(self.convert("surat shabd yog"), "सुरत शब्द योग")
        self.assertEqual(self.convert("yog autoscaling"), "yog autoscaling")

    def test_english_and_devanagari_queries_are_unchanged(self):
        for query in ["What is the man of yoga?", "मन को शांति कैसे मिलेगी?"]:
            self.assertEqual(self.convert(query), query)

    def test_database_without_the_table_leaves_query_unchanged(self):
        empty = sqlite3.connect(":memory:")
        self.addCleanup(empty.close)
        self.assertEqual(self.t.transliterate(empty, "shabd kya hai"), ("shabd kya hai", {}))


if __name__ == "__main__":
    unittest.main()

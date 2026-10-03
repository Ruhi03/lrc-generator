import unittest

from lrc_generator import LRCGenerator, _alignment_text


class LongVowelTests(unittest.TestCase):
    def test_kana_long_vowels(self):
        for text, expected in [
            ("キーホルダー", "キイホルダア"),
            ("スーパー", "スウパア"),
            ("きゃー", "きゃあ"),
            ("ティー", "ティイ"),
            ("コーー", "コオオ"),
            ("カ\u3099ー", "ガア"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(_alignment_text(text), expected)

    def test_targets_preserve_original_lines(self):
        generator = LRCGenerator()
        generator._vocab = {"<s>": 0, "キ": 1, "イ": 2, "ホ": 3,
                            "ル": 4, "ダ": 5, "ア": 6}
        lines = ["キーホルダー"]
        self.assertEqual(generator._targets(lines), ([1, 2, 3, 4, 5, 6], [(0, 6)]))
        self.assertEqual(lines, ["キーホルダー"])

    def test_unknown_vowel_still_raises(self):
        generator = LRCGenerator()
        generator._vocab = {"<s>": 0, "a": 1}
        for text in ["ー", "aー", "a ー"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                generator._targets([text])


if __name__ == "__main__":
    unittest.main()

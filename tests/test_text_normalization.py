import unittest

from kittenml import NormalizedTextResult, normalize_text
from kittenml.preprocess import chunk_text, expand_currency, expand_percentages


class TextNormalizationTests(unittest.TestCase):
    def test_issue_examples_normalize_for_tts(self):
        cases = {
            "Smith et al. 2024, pp. 31-35": "Smith et al twenty twenty-four pages thirty-one to thirty-five",
            "Fig. 2": "Figure two",
            "Dr. Rivera paid $12.50 at 3:05 p.m.": "Doctor Rivera paid twelve dollars and fifty cents at three oh five p m.",
            "Jan. 2026": "January twenty twenty-six",
            "version 2.4": "version two point four",
        }

        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(normalize_text(raw), expected)

    def test_comma_after_non_ascii_letter_is_not_a_number(self):
        # The number pattern used to match a bare "," here, and int("") raised ValueError.
        for text in ("café, ok", "Привет, мир", "Señor, 12 apples"):
            with self.subTest(text=text):
                self.assertIn(",", normalize_text(text))
        self.assertEqual(normalize_text("Señor, 12 apples"), "Señor, twelve apples")

    def test_commas_after_amounts_stay_outside_number_spans(self):
        raw = "Pay $10, $15 or $20."
        result = normalize_text(raw, return_spans=True)
        self.assertEqual(result.text, "Pay ten dollars, fifteen dollars or twenty dollars.")
        self.assertEqual(
            [raw[s.originalStartChar:s.originalEndChar] for s in result.spans],
            ["$10", "$15", "$20"],
        )
        self.assertEqual(expand_currency("$1,000, $5 K"), "one thousand dollars, five thousand dollars")
        self.assertEqual(expand_percentages("1,000%"), "one thousand percent")

    def test_symbols_next_to_commas_are_not_amounts(self):
        self.assertEqual(expand_currency("Enter $, then £."), "Enter $, then £.")
        self.assertEqual(expand_percentages("x,%,y"), "x,%,y")

    def test_normalizes_common_document_forms(self):
        cases = {
            "May 5, 2026": "May fifth, twenty twenty-six",
            "10:30 AM": "ten thirty a m",
            "$1,250.00": "one thousand two hundred fifty dollars",
            "9%": "nine percent",
            "v1.2.3": "v one point two point three",
        }

        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(normalize_text(raw), expected)

    def test_url_and_email_are_spoken_not_removed(self):
        normalized = normalize_text("Visit https://example.com or email hello@example.com.")

        self.assertIn("e x a m p l e dot c o m", normalized)
        self.assertIn("h e l l o at e x a m p l e dot c o m", normalized)

    def test_span_result_maps_replacements(self):
        result = normalize_text("Fig. 2", return_spans=True)

        self.assertIsInstance(result, NormalizedTextResult)
        self.assertEqual(result.text, "Figure two")
        self.assertEqual(
            [(span.originalStartChar, span.originalEndChar, span.reason) for span in result.spans],
            [(0, 4, "abbreviation"), (5, 6, "number")],
        )

    def test_chunking_does_not_split_common_abbreviations(self):
        self.assertEqual(
            chunk_text("Dr. Rivera paid $12.50 at 3:05 p.m."),
            ["Dr. Rivera paid $12.50 at 3:05 p.m."],
        )
        self.assertEqual(
            chunk_text("Smith et al. 2024, pp. 31-35"),
            ["Smith et al. 2024, pp. 31-35,"],
        )

    def test_unsupported_locale_fails_explicitly(self):
        with self.assertRaises(ValueError):
            normalize_text("Bonjour 2026", locale="fr-FR")


if __name__ == "__main__":
    unittest.main()

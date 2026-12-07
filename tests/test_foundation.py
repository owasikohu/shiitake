from pathlib import Path
import unicodedata
import unittest

from shiitake.catalog import build_catalog, codepoint, load_catalog, pilot, scalar
from shiitake.io import rows

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "data/charset.jsonl"


class CatalogTests(unittest.TestCase):
    def test_v1_scope(self):
        catalog = load_catalog(CATALOG)
        for char in ("∮", "∈", "☑", "😀", "①", "𝟏", "❤"):
            self.assertEqual(catalog[codepoint(char)].char, char)
        for char in ("❤️", "👩‍💻", "\ud800", "", "ab"):
            self.assertFalse(scalar(char))
            with self.assertRaises(ValueError):
                codepoint(char)
        for char in ("\x00", "\ufe0f", "\u200d", "\ue000", "\u0301", "\u0378"):
            self.assertNotIn(codepoint(char), catalog)
        self.assertEqual(unicodedata.normalize("NFKC", "①"), unicodedata.normalize("NFKC", "𝟏"))
        self.assertNotEqual(codepoint("①"), codepoint("𝟏"))
        self.assertEqual(list(catalog), sorted(catalog, key=lambda item: int(item[2:], 16)))

    def test_fixture_exclusion_counts_and_pilot(self):
        data = "0000;<control>;Cc\n222E;CONTOUR INTEGRAL;Sm\nFE0F;VARIATION SELECTOR-16;Mn\n1F600;GRINNING FACE;So"
        catalog, coverage = build_catalog(data, "FE0F ; Default_Ignorable_Code_Point", "1F600 ; Emoji_Presentation", "fixture")
        self.assertEqual([entry.char for entry in catalog], ["∮", "😀"])
        self.assertEqual(coverage["exclusions"]["default_ignorable"], 1)
        entries = list(load_catalog(CATALOG).values())
        result = pilot(entries)
        self.assertEqual(result, rows(ROOT / "data/pilot.jsonl"))
        self.assertEqual(len({row["id"] for row in result}), 300)
        self.assertEqual(len({row["stratum"] for row in result}), 14)


if __name__ == "__main__":
    unittest.main()

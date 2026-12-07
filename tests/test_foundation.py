from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unicodedata
import unittest

from shiitake.catalog import build_catalog, codepoint, load_catalog, pilot, scalar
from shiitake.dataset import Record, Review, Teacher, leakage_key, overlap, query_body_hash, split_gold
from shiitake.evaluation import evaluate
from shiitake.evidence import Source, fetch, ingest
from shiitake.io import digest, rows, write_rows
from shiitake.quality import EvidenceIndex, audit_report, audit_sample, validate_to_directory
from shiitake.workflows import load_seal, seal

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


class PipelineTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.catalog = load_catalog(CATALOG)

        def cldr(language, body):
            return f'<ldml><identity><language type="{language}"/></identity><annotations>{body}</annotations></ldml>'

        contents = {
            "ucd-data": "2208;ELEMENT OF;Sm\n222E;CONTOUR INTEGRAL;Sm",
            "ucd-names": "222E\tCONTOUR INTEGRAL\n\t= closed line integral\n\tx integral",
            "cldr-en": cldr("en", '<annotation cp="😀" type="tts">grinning face</annotation><annotation cp="❤️">heart</annotation>'),
            "cldr-ja": cldr("ja", '<annotation cp="😀" type="tts">にっこり笑う</annotation>'),
            "cldr-derived-ja": cldr("ja", '<annotation cp="😀" type="tts">異なる名前</annotation>'),
            "katex-symbols": r'defineSymbol(math, main, op, "\u222e", "\\oint");',
            "katex-docs": r'| $\oint$ `\oint` |',
        }
        self.sources = []
        self.cache = self.root / "cache"
        self.cache.mkdir()
        for identifier, content in contents.items():
            payload = content.encode()
            (self.cache / identifier).write_bytes(payload)
            self.sources.append(Source(identifier, f"https://example.invalid/{identifier}", identifier,
                                       "18.0.0" if identifier.startswith("ucd-") else "fixture", None,
                                       "ja" if identifier.endswith("-ja") else "en",
                                       "fixture", identifier != "cldr-derived-ja", digest(payload)))
        self.ingested = self.root / "ingested"
        ingest(self.sources, self.cache, self.catalog, self.ingested, offline=True)
        self.raw = self.ingested / "raw/evidence.jsonl"
        self.claims = self.ingested / "knowledge/claims.jsonl"
        self.index = EvidenceIndex(rows(self.raw), rows(self.claims))

    def cited(self, target, kind="canonical_name"):
        return tuple(next(claim["evidence_ids"] for claim in rows(self.claims)
                          if claim["target"] == target and claim["kind"] == kind))

    def draft(self, identifier, query, targets, locale="en", **kwargs):
        return Record(identifier, query, locale, targets, "semantic", "medium", "Synthetic test fixture",
                      "exact" if len(targets) == 1 else "multi" if targets else "unanswerable",
                      "human", "fixture-author", **kwargs)

    def approval(self, record):
        # Simulated attestation for exercising the workflow in a temporary test directory.
        return Review(record.id, query_body_hash(asdict(record)), "fixture-reviewer",
                      "2026-12-08", "approve", "Simulated approval in a synthetic test.")

    def test_ingestion_provenance_and_metadata(self):
        claims = rows(self.claims)
        self.assertTrue(any(item["locale"] == "ja" and item["text"] == "にっこり笑う" for item in claims))
        self.assertFalse(any(item["text"] in {"heart", "異なる名前"} for item in claims))
        self.assertTrue(any(item["kind"] == "documented_command" and item["target"] == "U+222E" for item in claims))
        self.assertTrue(any(item["kind"] == "katex_command" for item in claims))
        self.assertTrue(any(item["context"] is None for item in rows(self.raw)))
        allowed = [replace(item, redistribute=True) for item in self.sources]
        directory = self.root / "conflict"
        ingest(allowed, self.cache, self.catalog, directory, offline=True)
        self.assertEqual(rows(directory / "knowledge/conflicts.jsonl")[0]["kind"], "short_name")
        metadata = self.root / "metadata"
        ingest(allowed, self.cache, self.catalog, metadata, offline=True, metadata_only=True)
        self.assertTrue(all(item["context"] is None for item in rows(metadata / "raw/evidence.jsonl")))
        self.assertEqual(rows(metadata / "knowledge/claims.jsonl"), [])
        with self.assertRaisesRegex(ValueError, "Missing cached source"):
            fetch(self.sources[0], self.root / "missing", offline=True)
        (self.cache / self.sources[0].id).write_text("corrupt")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            fetch(self.sources[0], self.cache, offline=True)

    def test_full_fixture_intake_and_audit(self):
        evidence = self.cited("U+222E")
        draft = self.draft("held-1", "friendly smiling face", ("U+1F600",), evidence_ids=self.cited("U+1F600", "short_name"))
        no_match = self.draft("held-2", "何も該当しない長いテスト", (), "ja")
        pending = self.draft("pending", "another unknown fixture", ())
        drafts, reviews, sealed = (self.root / name for name in ("drafts", "reviews", "seal"))
        write_rows(drafts, map(asdict, [draft, pending, no_match]))
        write_rows(reviews, map(asdict, [self.approval(draft), self.approval(no_match)]))
        seal(drafts, reviews, CATALOG, self.raw, sealed, seed="fixed", test_fraction=.25)
        gold, manifest = load_seal(sealed, CATALOG, self.raw)
        self.assertEqual({record.id for record in gold}, {"held-1", "held-2"})
        self.assertEqual(manifest["unsealed_draft_count"], 1)
        again = self.root / "seal-again"
        seal(drafts, reviews, CATALOG, self.raw, again, seed="fixed", test_fraction=.25)
        self.assertEqual((sealed / "manifest.json").read_bytes(), (again / "manifest.json").read_bytes())

        name = Record("structured", "element of", "en", ("U+2208",), "name", "easy", "",
                      "single", "structured", "fixture-producer", self.cited("U+2208"))
        teacher = Teacher("fake-model", "prompt-1", "family-1", "a" * 64, 2, .5)
        disagreement = replace(name, id="mislabel", targets=("U+222E",), hard_negatives=("U+2208",),
                               origin="teacher", evidence_ids=evidence, teacher=teacher)
        copied = replace(disagreement, id="copied", query="find friendly smiling face please")
        invalid = replace(name, id="invalid", targets=("U+D800",))
        ambiguity = replace(name, id="ambig", answer="multi", targets=("U+2208", "U+222E"),
                            evidence_ids=name.evidence_ids + evidence)
        generated_file = self.root / "generated.jsonl"
        generated = [name, disagreement, copied, invalid, ambiguity]
        write_rows(generated_file, map(asdict, generated))
        output = self.root / "validation"
        validate_to_directory(generated_file, CATALOG, self.raw, self.claims,
                              self.ingested / "attribution.json", sealed, output)
        self.assertEqual([item["id"] for item in rows(output / "accepted/train.jsonl")], ["structured"])
        verdicts = {item["id"]: item for item in rows(output / "qa/verdicts.jsonl")}
        self.assertIn("possible_false_hard_negative", verdicts["mislabel"]["flags"])
        self.assertIn("cross_method_duplicate", verdicts["mislabel"]["flags"])
        self.assertIn("ambiguity_review", verdicts["ambig"]["flags"])
        self.assertEqual(verdicts["copied"]["reasons"], ["held_out:copied_query"])
        self.assertEqual(verdicts["invalid"]["tier"], "rejected")
        manifest_text = (output / "manifest.json").read_text()
        self.assertNotIn(draft.query, manifest_text)
        self.assertNotIn(draft.id, manifest_text)
        sample = audit_sample(generated, per_stratum=1, seed="test")
        self.assertEqual(len(sample), 1)
        self.assertIsNone(audit_report(sample, {})["strata"]["en/name"]["reviewed_precision"])
        with (sealed / "test.jsonl").open("ab") as stream:
            stream.write(b"\n")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            load_seal(sealed, CATALOG, self.raw)

    def test_review_integrity_and_transitive_split(self):
        records = [
            self.draft("a", "a source query", (), family="group"),
            self.draft("b", "another phrase", (), family="group"),
            self.draft("c", "another phrase", ()),
            self.draft("d", "unrelated Japanese", (), "ja"),
        ]
        reviews = {record.id: self.approval(record) for record in records}
        evidence = self.index.evidence
        dev, test = split_gold(records, reviews, self.catalog, evidence, seed="seed")
        self.assertTrue({"a", "b", "c"} <= {row.id for row in dev}
                        or {"a", "b", "c"} <= {row.id for row in test})
        with self.assertRaisesRegex(ValueError, "stale review"):
            split_gold([replace(records[0], query="changed")] + records[1:],
                       reviews, self.catalog, evidence, seed="seed")
        with self.assertRaisesRegex(ValueError, "Invalid evaluation draft"):
            split_gold([replace(records[0], origin="structured")] + records[1:],
                       reviews, self.catalog, evidence, seed="seed")
        self.assertEqual(overlap(leakage_key(records[0]), leakage_key(records[1])), "document_or_family")
        self.assertEqual(overlap(leakage_key(records[1]), leakage_key(records[2])), "exact_query")

    def test_eval_metrics(self):
        samples = [self.draft("one", "multi", ("U+2208", "U+222E")),
                   self.draft("two", "none", (), "ja"), self.draft("three", "exact", ("U+2611",))]
        predictions = {"multi": ["U+2209", "U+222E"], "none": ["U+2208"], "exact": ["U+2611"]}
        result = evaluate(samples, lambda query, locale, k: predictions[query], self.catalog)
        self.assertEqual(result["groups"]["answer"]["multi"]["recall_at_k"], .5)
        self.assertEqual(result["groups"]["answer"]["multi"]["mrr_at_k"], .5)
        self.assertEqual(result["groups"]["locale"]["ja"]["no_match_false_positive_rate"], 1)
        self.assertEqual(result["macro_by_locale"]["top1"], .5)


if __name__ == "__main__":
    unittest.main()

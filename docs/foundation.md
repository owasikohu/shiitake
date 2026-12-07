# Foundation decisions

- Unicode 18.0.0 and CLDR 49 are independently versioned. Catalog IDs are canonical U+ IDs and carry no locale or normalization.
- The approximately 3,000-class catalog is a policy selection. The 300-entry pilot is a separate, deterministic sample with explicit confusable families. Building both from public input does not generate any queries.
- Evaluation uses `exact`, `multi` and `unanswerable`. Training calls the first case `single`. Evaluation review records are separate from authoring inputs and explicitly bind to record hashes. Real human authorship and review are operator attestations.
- Evaluation tooling and review workflow precede human collection of 300 queries per language. Sealed test content lives outside the repository and is handled by a separate custodian.
- Kaggle setup and an infrastructure-only smoke test precede model training. The 30-hour cap is GPU-enabled notebook wall time across sessions, with a one-hour cap for environment work.

## Catalog and pilot

`data/charset.jsonl` is sorted by numeric codepoint. Each row has `id`, `char`, `codepoint`, `category` (the UCD general category), `unicode_name`, `selection_reason` (the catalog stratum) and `version`. The release catalog contains 3,430 candidates. `data/coverage.json` contains counts by both category and selection stratum, mutually exclusive exclusion counts, and the three UCD input hashes. UnicodeData supplies assignments and names. DerivedCoreProperties supplies default-ignorable values. Emoji data supplies the emoji presentation and component properties.

The [selection table](../src/shiitake/catalog.py) covers selected operators and numerals, arrow ranges, geometric shapes, technical symbols, musical notation, enclosed forms, currency and miscellaneous symbols. Default-presentation emoji with the Emoji_Component property removed take priority over overlapping ranges. Text-presentation symbols can qualify through the selection table. Categories C, M and Z and default-ignorable values are excluded, including unassigned values, surrogates, private use, whitespace and standalone combining marks. U+2764 can be emitted as a scalar. U+2764 plus U+FE0F and ZWJ sequences are outside the output contract. Compatibility forms such as U+2460 and U+1D7CF preserve their own IDs.

The pilot seeds six explicit confusable families and fills the remaining slots round-robin across the eight primary selection strata using a fixed SHA-256 ordering. The pilot contains IDs and strata only. Use it as the initial data collection scope.

## Sources and redistribution

`data/sources.lock.json` is the source and license attribution manifest. It contains pinned URLs, releases or commit IDs, version dates where available, original languages, SHA-256 digests and redistribution settings. License texts and their hashes are included under `data/licenses/`. The primary sources are [Unicode 18.0.0](https://www.unicode.org/versions/Unicode18.0.0/) and [CLDR 49](https://cldr.unicode.org/index/downloads). The KaTeX adapter extracts literal single-scalar command mappings from pinned MIT-licensed source. The corresponding published supported-functions documentation contributes a curated `\oint` example. The code and docs are linked to the same KaTeX commit in the lock.

The raw evidence records are source IDs plus target IDs, line or element locators, contexts, hashes and extraction methods. Join on source ID to obtain the URL, title, revision, language and license. UCD, KaTeX, and NamesList contexts preserve the source line. CLDR contexts are XML elements serialized by the adapter. The source hash always covers the downloaded bytes. NamesList contributes documented annotation lines while UnicodeData provides assignments and canonical names. Claims retain one or more evidence IDs plus an evidence classification. Alternative exclusive names and multi-target KaTeX commands become conflict items.

Pass `shiitake ingest --metadata-only --output artifacts/metadata` to export hashes, locators and source metadata with no source context or claim text. Per-source `redistribute: false` applies that restriction just to the specified source. Keep downloaded cache bytes private for sources without redistribution permission. Follow the individual data licenses when distributing evidence or derived artifacts. The package source uses BSD-3-Clause.

## Dependency order and stop conditions

| Work | Prerequisites |
| --- | --- |
| #2 catalog, #3 ingestion | #1, then #2 for #3 |
| #4 benchmark, #10 QA, #11 Kaggle | #2/#3 for #4. #2/#3/#4 for #10. #1/#2/#4 for #11 |
| #5 lexical baseline | #2/#3/#4 |
| #6 embeddings | #2/#3/#4/#5. #11 for GPU execution |
| #7 forward teacher, #8 reverse web extraction | #2/#3/#4/#10 |
| #9 contrastive examples | #2/#3/#4/#7/#8/#10 |
| #12 classifier | #2/#4/#10/#11. #5/#6 for comparisons |
| #13 ablations | #4/#5/#6/#7/#8/#9/#10/#11/#12 |
| #14 dev error mining | #4/#9/#10/#12 and initial #13 comparisons |
| #15 package search and CLI | #2/#5. #6/#12/#13 for neural backends |
| #16 release docs and benchmarks | #1/#2/#3/#4/#5/#10/#13/#15 |

Implement #5 against the shared harness while collecting real benchmark annotations. Publish measurements only after reviewers approve and seal the relevant split. Evaluate teacher pilots for source grounding, ambiguity, leakage and duplication before scaling. Use dev for experiment selection and the sealed test for the final selected configuration. Track resource caps as written in #1 and reduce or stop runs when the remaining quota or measured throughput makes them infeasible.

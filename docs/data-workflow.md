# Evaluation and training data workflow

## JSONL contracts

One UTF-8 JSON object per line. The Python types in [dataset.py](../src/shiitake/dataset.py) are the reference schema.

| Field | Meaning |
| --- | --- |
| `id`, `query`, `locale` | Stable record ID, original user-like wording, and `ja` or `en` |
| `targets`, `answer` | List of distinct catalog U+ IDs. One ID for evaluation `exact` or training `single`, at least two for `multi`, empty for `unanswerable` |
| `intent`, `difficulty`, `notes` | Intent is `name`, `semantic`, `visual`, `colloquial`, `contextual`, `hard-confusable`, `ambiguous`, or `out-of-catalog`. Difficulty is `easy`, `medium` or `hard`. Use notes to explain labeling decisions |
| `origin`, `author` | `human`, `structured` or `teacher`, plus the author or producer identifier |
| `evidence_ids` | Stable references into the ingested evidence. Each positive target requires at least one matching citation |
| `source_documents`, `source_spans`, `family` | Optional lists of stable source document IDs and source span SHA-256 hashes, plus an optional shared paraphrase/prompt family ID. Populate these for derived wording |
| `hard_negatives` | Optional list of catalog IDs for contrastive QA |
| `teacher` | Required for teacher-origin records. Contains `model_revision`, `prompt_revision`, `prompt_family`, `raw_response_sha256`, integer `seed` and `temperature` |

## Human review and sealing

1. Recruit ja/en authors and independent reviewers. Use the pilot to cover naming, meaning/use, visuals, colloquial phrasing, confusables, ambiguity and no-match. Aim for 300 reviewed queries per language. Keep all authoring files private.
2. Authors create draft records with `origin: human` and cite evidence for each acceptable target. Reviewers check natural phrasing, locale, intent, difficulty, full target set, plausibility of no-match, provenance and any copied source or paraphrase grouping. Inspect U+ IDs as well as glyphs.
3. Create a queue, then fill in each review's reviewer ID, ISO review date, decision (`approve`, `revise`, or `reject`) and rationale. Remove incomplete queue entries before sealing. A change to a record invalidates its previous review hash. Use a new queue for revised records.
4. The evaluation custodian seals the approved records. Keep the full sealed directory private. Share only the verified dev subset and approved aggregate metrics with experimenters. Keep the test data and IDs away from generation, tuning and mining. The custodian runs training intake checks and final scoring locally.

```sh
uv run --locked shiitake review-queue --drafts artifacts/private/drafts.jsonl \
  --output artifacts/private/reviews.jsonl

uv run --locked shiitake seal --drafts artifacts/private/drafts.jsonl \
  --reviews artifacts/private/reviews.jsonl --evidence artifacts/evidence/raw/evidence.jsonl \
  --output artifacts/private/seal-v1

uv run --locked shiitake evaluate --seal artifacts/private/seal-v1 --split dev \
  --evidence artifacts/evidence/raw/evidence.jsonl --output artifacts/dev-results.json
```

Sealing binds reviewed records to the catalog and evidence hashes, records split IDs, and keeps connected groups together. It uses exact/near query checks, evidence spans and source/prompt families. Group sizes can shift the achieved split ratio. Check locale and intent coverage before publishing a benchmark version. Local hashes detect inconsistent inputs. Access control and real review attestations remain the custodian's responsibility. This checkout contains zero human-reviewed evaluation items.

The default CLI ranker abstains on every query, for testing metric computation. Supply `--predictions` with one JSONL object per split ID containing `id` and a ranked `targets` list. CLI latency measures in-process lookup. Use the typed `evaluate()` API with a ranker callback to measure inference latency. Metrics include any-valid Top-1 and Top-5, Recall@K across all acceptable answers, truncated reciprocal rank and false positives for no-match, with per-language and per-intent macro averages.

## Quality gate and audit

Keep inputs in separate private locations for raw evidence, generated records, accepted training data and sealed evaluation. Keep raw teacher responses with the generation producer and reference them by hash. Run validation with the custodian's seal. Its output contains training IDs and holdout counts. Holdout IDs stay in the seal manifest.

```sh
uv run --locked shiitake validate --generated artifacts/generated/pilot.jsonl \
  --evidence artifacts/evidence/raw/evidence.jsonl --claims artifacts/evidence/knowledge/claims.jsonl \
  --attribution artifacts/evidence/attribution.json --seal artifacts/private/seal-v1 \
  --output artifacts/validation-v1
```

The accepted file contains only silver examples. Silver requires an independent source name or alias lookup matching the query, target set and cited evidence. Semantic, ambiguous, unanswerable, suspicious hard-negative, or retrieval-disagreement cases stay bronze for review. Invalid schema, missing evidence and detected holdout leakage are rejected. Only the evaluation review workflow emits gold.

Leakage checks compare NFKC/casefolded query text, source hashes, document IDs, and shared family IDs. A contained normalized string of at least eight characters is treated as possible copying. Similar strings of at least five characters are compared with a sequence-similarity threshold of 0.85. These checks do not catch all translated or semantic paraphrases. Preserve source and prompt relationships at production time, and review suspicious cases. Use the same Python 3.12 environment for normalization across runs.

Use `audit-sample --generated PATH --per-stratum 5 --output PATH` to draw a deterministic sample by locale and intent. Generate the review form with `review-queue`, collect independent judgments, then use `audit-report --sample PATH --reviews PATH --output PATH`. It reports approval fractions among reviewed items for each stratum, pending counts and failure notes. Review samples from separate QA tiers independently if estimating tier-specific precision. There are no real pilot audit judgments yet. The offline test exercises the entire intake path with simulated review attestations in a temporary directory.

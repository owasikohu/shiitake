# shiitake

shiitake is a Japanese and English semantic Unicode retrieval engine in development. A v1 candidate is exactly one assigned Unicode scalar value. The Python core is general-purpose and is designed for consumers to display or use the ranked results. Candidate IDs are language-neutral, and compatibility characters retain their original identity. The intended inputs include English “closed contour integral” and Japanese「チェック済みの四角い箱」. This foundation supplies data and evaluation tooling for those queries. Retrieval will arrive with the baselines.

## Foundation quickstart

Use Python 3.12 and uv 0.11.26 for reproducible runs. The CPU package has zero runtime dependencies.

```sh
uv sync --locked --python 3.12
uv run --locked shiitake catalog
uv run --locked shiitake ingest
uv run --locked python -m unittest discover -s tests -v
```

The catalog command rebuilds the checked-in catalog, coverage report and 300-codepoint pilot. Ingestion writes a source-attributed knowledge base under `artifacts/evidence/`. These commands cache verified input bytes. Add `--offline` to require an already populated cache. Tests run offline with synthetic fixtures.

- [Catalog policy, source provenance and roadmap](docs/foundation.md)
- [Human review, sealed evaluation and validation](docs/data-workflow.md)
- [Kaggle T4 environment and resume instructions](docs/kaggle.md)

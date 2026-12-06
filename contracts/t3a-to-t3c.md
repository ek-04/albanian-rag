# Contract v0: T3-A (corpus) -> T3-C (search and RAG)

Status: PROPOSAL by T3-C, to be approved by T3-A in a pull request.

Owner: T3-A
Format: Parquet or JSONL, one row per document
Update frequency: full export at handover, then weekly
Location: shared repository or agreed download script (no large files in Git)

| Field      | Type   | Description                              |
|------------|--------|------------------------------------------|
| doc_id     | string | stable unique id                         |
| source     | string | wikipedia, news, culturax, hplt, ...     |
| url        | string | original URL (needed for citations)      |
| title      | string | title, may be empty                      |
| text       | string | cleaned text                             |
| language   | string | "sq"                                     |
| dialect    | string | gheg / tosk / unknown (optional)         |
| crawl_date | date   | collection date                          |
| license    | string | licence of the source                    |

Quality guarantees: deduplicated, language sq, no personal data, UTF-8.

# Contract v0: T3-B (topics, entities) -> T3-C (optional filters)

Fields added per doc_id: topic (string), entities (array of {text, type}).
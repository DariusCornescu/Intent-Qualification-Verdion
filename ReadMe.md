# Intent Qualification

Takes a free-text company search such as "Public software companies with more than 1,000 employees" and returns the companies from a dataset that actually qualify, ranked, with the reasoning trace that led to each verdict.

Built for the Veridion engineering challenge on a dataset of 477 company profiles. The design notes, trade-offs and error analysis are in [WRITEUP.md](WRITEUP.md).

![Web UI: pipeline log on the left, qualified companies on the right](image-2.png)

*A complex query in the web UI: 477 companies, 36 after hard filters, top 30 scored, 15 qualified by the LLM.*

## How it works

Embedding similarity finds companies that sound like the query, which is not the same as companies that qualify. So the query is first turned into structured requirements, then the dataset is narrowed in stages, cheapest first. A complexity label set in step 1 decides how far each query travels.

```mermaid
flowchart LR
    Q[Query] --> S0[0. Parse intent]
    S0 --> S1[1. Hard filters]
    S1 -->|simple| R1[Results]
    S1 -->|moderate / complex| S2[2. Retrieval + RRF fusion]
    S2 -->|moderate| R2[Ranked results]
    S2 -->|complex| S3[3. LLM verdict]
    S3 --> R3[Qualified results]
```

1. **Query to parsed intent** (`code/query_analysis/`). `llm_extractor.py` sends the query to `gpt-4o-mini` (temperature 0, JSON output) and gets back locations, numeric ranges, industry terms, business model and a complexity label. `validators.py` then cross-checks it deterministically: regex re-parses the numbers and wins on disagreement, `code/taxonomy.py` maps countries, regions and industry terms to ISO codes and NAICS prefixes using the dictionaries in `taxonomy/`, negations such as "outside of China" become exclusion filters, and `code/geocoding.py` resolves "near Berlin" to coordinates and a radius. `analyzer.py` orchestrates the steps and `training_logger.py` appends every validated pair to `training/stage0_pairs.jsonl`.
2. **Hard filters** (`code/hard_filters.py`). Pass/fail checks on country or geo radius, employee count, revenue, founding year, public/private and NAICS prefix. A company with a missing field passes that filter instead of being dropped. If the NAICS filter leaves fewer than `max(3, 1% of the dataset)` companies, it is relaxed and NAICS becomes a scoring signal instead.
3. **Retrieval** (`code/soft_scoring/signals.py`, `scoring_index.py`). Five independent signals score the survivors: BM25 over company text, cosine similarity of `all-MiniLM-L6-v2` embeddings, AND/OR keyword match trees, hierarchical NAICS similarity and business-model overlap. Company embeddings and the BM25 index are built once at startup; embeddings are cached on disk keyed by a SHA-256 hash of the company texts.
4. **Fusion** (`code/soft_scoring/scorer.py`). The signals are combined with Reciprocal Rank Fusion (`k = 60`), which works on ranks and so needs no hand-tuned weights. Scores are normalized to 0-1 and the top K are kept (30 in the web app, 40 in the CLI).
5. **Qualification verdict** (`code/llm_qualifier.py`). Complex queries only. The top K go to `gpt-4o-mini` in batches of 8; each company gets `qualified`, a confidence and a one or two sentence reason. Final score is `0.3 * fused score + 0.7 * LLM confidence`. If a batch call fails, those companies fall back to their fused score.

Simple queries stop after step 2 (every survivor gets score 1.0), moderate queries stop after step 4. `solution.py` (CLI) and `app.py` (API) wire the stages together.

## A worked example

Query from `data/queries.json`:

> Companies that manufacture or supply critical components for electric vehicle battery production

The pipeline needs an OpenAI key for step 1, so this example is assembled from artifacts in the repo rather than a fresh run. The parsed intent below is the record the pipeline logged for this exact query in `training/stage0_pairs.jsonl` (keyword list shortened):

```json
{
  "input": "Companies that manufacture or supply critical components for electric vehicle battery production",
  "output": {
    "locations": null,
    "employee_count_min": null,
    "revenue_min": null,
    "is_public": null,
    "industry_keywords": ["battery supply chain", "battery pack assembly", "solid-state batteries", "automotive electronics", "..."],
    "business_model_keywords": ["manufacturer"],
    "naics_codes": ["3359"],
    "complexity": "complex"
  },
  "confidence": 0.6
}
```

No location or size constraints, one NAICS prefix, and a `complex` label, so the query goes through all stages. The screenshot at the top shows the UI running a close variant of it (with "outside of China" appended, which adds an exclusion filter): 477 companies became 36 after hard filters, the top 30 were scored, and the LLM qualified 15. The first five were QuantumScape (0.920), Greenbatt Technology (0.882), Nascent Materials (0.880), CIDEcell (0.835) and NexTech Batteries (0.828), in 32.6 s end to end.

`GET /api/query` returns this shape (see `app.py`):

```text
query           the original string
compiled        complexity, confidence, hard_filters [{field, op, value}], semantic keywords,
                match_trees, naics_was_relaxed
pipeline_trace  [{stage, action, detail}] - every decision taken along the way
stages          one entry per stage reached, with input/output counts
results         [{name, score, stage, qualified, reasoning, website, address, country_code,
                  year_founded, employee_count, revenue, is_public, naics, description,
                  business_model, target_markets, core_offerings}]
elapsed         seconds
```

`stage` on each result is `hard_filter`, `soft_score`, `llm_qualified` or `soft_score_fallback`, so you can see how deep the pipeline went for it. `reasoning` is only filled in by the LLM stage.

## Results

There is no labelled ground truth for this dataset, so there are no precision or recall numbers. What the repo does contain:

- **Stress test, 22 queries in 6 groups** ([WRITEUP.md, section 7](WRITEUP.md)): numeric parsing, negation, geo-proximity, impossible or vague queries, supply-chain reasoning and niche industries. Judged by hand: 12 pass, 4 partial, 5 fail, and 1 that is technically correct but useless ("Companies" returns all 477). The failures are listed under [Limits](#limits-and-next-steps).
- **Batch run of 12 queries in the UI** (screenshot below): 183 companies returned in total in 134 s. Most queries took about 3 s (two took 6 to 10 s); the three slowest, all reasoning-heavy, took 28 to 34 s each.
- **Cost**: about $0.0004 per query for the intent-parsing call, measured as $0.20 over 500 requests (WRITEUP.md, section 6).
- **Local parser proof of concept**: Qwen2.5-1.5B-Instruct fine-tuned with QLoRA on 162 logged pairs (137 train, 25 eval) in `training/finetune_colab.ipynb`. Validation loss went from 0.928 to 0.264 over 5 epochs ([image.png](image.png)). It handled simple queries but often produced truncated, invalid JSON on longer ones ([image-1.png](image-1.png)), so it is not wired into the pipeline.

![Batch mode: 12 queries with result counts and timings](image-3.png)

## Tech stack

| Area | What is used |
|---|---|
| Language | Python (the Docker image uses 3.11) |
| Intent parsing and verdict | OpenAI `gpt-4o-mini` through the `openai` SDK |
| Retrieval | `rank-bm25`, `sentence-transformers` (`all-MiniLM-L6-v2`), NumPy |
| API | FastAPI + Uvicorn |
| UI | One static file, `frontend.html`: React 18 and Babel loaded from a CDN, no build step |
| Packaging | Dockerfile + docker-compose |
| Tests | pytest |

## Repo layout

```text
app.py                 FastAPI server: API endpoints + serves frontend.html
solution.py            CLI and the QualificationPipeline class (run.py is a thin wrapper)
frontend.html          Single-page UI (single and batch mode, pipeline log)
code/
  models.py            Dataclasses: CompanyProfile, ParsedQuery, QualificationResult, ...
  query_analysis/      Step 1: LLM extraction, regex/taxonomy validation, training logger
  taxonomy.py          Loads the dictionaries in taxonomy/
  geocoding.py         City coordinates and radius inference for "near X" queries
  hard_filters.py      Step 2, including the distance check for geo queries
  soft_scoring/        Steps 3-4: signals, scoring index, RRF
  llm_qualifier.py     Step 5
  finetune.py          QLoRA fine-tuning script for a local intent parser (experimental)
taxonomy/              countries + regions, industries -> NAICS, business models, ambiguity phrases
data/
  companies.jsonl      477 company profiles, one JSON object per line
  queries.json         12 example queries
  data_analysis.ipynb  Exploratory analysis of the dataset
training/              Logged query -> parsed-intent pairs and the Colab fine-tuning notebook
tests/                 One module per stage
WRITEUP.md             Design decisions, trade-offs, error analysis, scaling notes
```

## Running it

An OpenAI API key is required to run queries: intent parsing has no offline path. Without a key the server still starts, `/api/query` answers 503, and the UI offers a "Try demo" button that replays one result stored in `frontend.html`.

Environment variables (see `.env.example`):

| Name | Required | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | yes, for any real query | Intent parsing and the LLM verdict |

### Local Python

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then set OPENAI_API_KEY in .env
python app.py               # http://127.0.0.1:8000
```

`python app.py --port 8080 --host 0.0.0.0 --data path/to/companies.jsonl` changes the defaults. Run everything from the repo root; the package is named `code`, so imports break from inside that folder. The first start downloads the embedding model (about 90 MB) unless it is already cached.

### Docker

```bash
cp .env.example .env        # compose reads this file, so it must exist
docker compose up --build   # http://localhost:8000
```

The image downloads the embedding model at build time.

### Command line

```bash
# one query
python solution.py --data data/companies.jsonl --query "Pharmaceutical companies in Switzerland"

# every query in a JSON array of strings, written to results.json
python solution.py --data data/companies.jsonl --queries data/queries.json --output results.json
```

Options: `--top-k` (default 40) and `--model` (default `gpt-4o-mini`). The CLI prints a per-stage summary and writes `[{query, total_qualified, companies: [{name, score, stage, qualified, reasoning, website, address, description}]}]`.

### API

| Method | Path | What it does |
|---|---|---|
| GET | `/` | Serves the web UI |
| GET | `/api/status` | Company count, whether an LLM client is available, model name, top K |
| GET | `/api/query?q=...` | Runs the pipeline for one query and returns results with the full trace |
| POST | `/api/batch` | Body `{"queries": ["...", "..."]}`, at most 50, run sequentially |
| POST | `/api/llm-toggle` | Body `{"enabled": true}`; disabling is rejected with 400 because parsing needs the LLM |

FastAPI also serves interactive docs at `/docs`.

## Tests

```bash
pip install pytest
python -m pytest tests -v
```

73 tests, one module per stage: taxonomy and numeric parsing (`test_stage0.py`), hard filters including missing-data tolerance and NAICS relaxation (`test_stage1.py`), signals and RRF normalization (`test_stage2.py`), batching, result parsing and fallback of the LLM verdict (`test_stage3.py`). The LLM client is mocked, so no API key is needed. `pytest` is not listed in `requirements.txt`.

## Limits and next steps

Known limits, most of them documented with examples in WRITEUP.md:

- **No offline mode.** Every query needs one LLM call for parsing; without a key nothing runs.
- **No quantitative evaluation.** Quality was judged by hand on 22 queries. A labelled set of query/company pairs is the first thing missing.
- **Confidently wrong when the data does not cover the query.** "Supply raw materials for semiconductor manufacturing" and "Firms competing with insurance companies using AI" returned unrelated companies. The web app forces an LLM check when NAICS was relaxed and scores are low, but there is no minimum-confidence cutoff.
- **Taxonomy noise.** Ordinary words trigger industry codes ("good" matched "goods", "private" matched "private equity"), and keyword expansion pulls in unrelated terms: the logged intent for the example above also contains logistics keywords.
- **Niche industries.** "Space debris removal companies" was labelled simple, NAICS was relaxed, and all 477 companies came back unranked. "Quantum computing startups" ranked large IT consultancies first.
- **Duplicates.** The same company can appear twice in results; there is no deduplication.
- **Latency.** Queries that reach the LLM verdict took about 30 s in the batch run above; batches are sent one after another.
- **Small scale.** Filtering is a Python loop and similarity is brute-force NumPy over 477 rows. The parsed-intent cache is in memory only.
- **CLI and web app differ.** `solution.py` keeps the top 40 with no score threshold; `app.py` keeps the top 30 above 0.05 and has the forced LLM check. Results for the same query can differ between them.
- **Not hardened.** The API has no authentication and allows any CORS origin. It is a local demo.
- **Repo hygiene.** `.gitignore` lists `data/cache/` and `training/stage0_pairs.jsonl`, but both are tracked. `code/finetune.py` refers to a data-generation script that is not in the repo.

Next steps, in order:

1. Build a labelled evaluation set and report precision and recall per query type.
2. Add a minimum-confidence cutoff to the LLM verdict so "no match" is a possible answer.
3. Add a stopword list to the taxonomy matcher and upgrade a query to moderate whenever NAICS is relaxed.
4. Deduplicate results by website.
5. Run the verdict batches concurrently.
6. Collect more logged pairs and retry the local parser, keeping the API as fallback for low-confidence queries.
7. For larger datasets, move filters to an indexed database and similarity search to a vector index (WRITEUP.md, section 8).

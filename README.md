# EvalQL

Ask a data question in natural language, choose one or more models, and compare their SQL and answers in a polished terminal workspace. Models are served through OpenRouter, so a single API key can power the comparison. The Evals tab measures each model's SQL generation, answer generation and overall pipeline.

## Screenshots

**Chat**: ask a question, then read each configuration's answer, SQL, tokens, cost and a timing breakdown per step.

![Chat tab: answer, token and cost analysis, and timing per stage](docs/images/chat.png)

**Evals, SQL generator**: accuracy, exact match, hallucinations, latency and cost of the SQL step.

![Evals tab: SQL generator metrics for a configuration](docs/images/evals-sql-generator.png)

**Evals, overall pipeline**: reliability, end-to-end latency percentiles, tokens and total cost.

![Evals tab: overall pipeline metrics and latency percentiles](docs/images/evals-overall-pipeline.png)

## Data

The database is built from [AdventureWorks](https://learn.microsoft.com/en-us/sql/samples/adventureworks-install-configure), Microsoft's sample database for a fictional bicycle manufacturer. Five of its production and purchasing tables were exported to Excel (`data/raw/`) and loaded into SQLite (`data/database.db`) by `scripts/build_database.py`:

| Table in SQLite | AdventureWorks source | Rows | Contents |
|---|---|---|---|
| `Product_Product` | `Production.Product` | 504 | Product catalog: name, number, color, size, costs, list price, product line, class, style, sell dates |
| `PurchaseOrderDetails_PurchaseOrderDetail` | `Purchasing.PurchaseOrderDetail` | 8,845 | Purchase order lines: due date, product, quantities ordered, received, rejected and stocked, unit price, line total |
| `TransactionHistory_TransactionHistory` | `Production.TransactionHistory` | 65,535 | Inventory transactions: product, referenced order, date, type, quantity, actual cost |
| `workOrder_WorkOrder` | `Production.WorkOrder` | 65,535 | Manufacturing work orders: product, ordered, stocked and scrapped quantity, start, end and due dates, scrap reason |
| `workOrderRouting_WorkOrderRouting` | `Production.WorkOrderRouting` | 59,832 | Manufacturing steps per work order: operation sequence, location, scheduled and actual dates, resource hours, planned and actual cost |

Every table links to `Product_Product` through `ProductID`, and routing steps link to work orders through `WorkOrderID`. The database declares no foreign keys, so the model infers these relationships from column names. Two tables stop at 65,535 rows, the old Excel row limit, so they hold part of the original data; golden results describe the data as loaded.

Join paths, data quirks and the assumptions behind the golden questions are in [docs/dataset_plan.md](docs/dataset_plan.md).

## Setup

Requires Python 3.11+.

```bash
python -m venv venv
venv\Scripts\activate                   # macOS/Linux: source venv/bin/activate
python -m pip install -e ".[scripts]"     # installs the evalql package and its commands
python scripts/build_database.py          # builds data/database.db from the workbooks in data/raw/
```

Then add your OpenRouter API key in the app's **Settings** tab (`F4`), or copy `.env.example` to `.env` and set `OPENROUTER_API_KEY`. Models, temperature and retries are edited in the **Settings** tab; the defaults live in `src/evalql/config.py`.

## Run

```bash
evalql              # or: python -m evalql
```

`F1` opens the **Chat** tab, `F2` **Evals**, `F3` **Datasets** and `F4` **Settings**.

Chat and Evals compare **configurations**: a pair of models, one that writes the SQL and one that writes the answer from its rows (the same model, or a lighter, cheaper one). Build the list with **⚙ Configs** (Chat, `Ctrl+P`) or **⚙ SQL → answer…** (Evals): pick a SQL model and an answer model, **+ Add**, repeat, **Apply**.

The **Chat** tab includes a question input, the configuration list, and result cards containing the natural-language answer, generated SQL, returned rows, token count, cost and a **Timing** table: each LLM call (our timer, transport attempts, the provider that served it, OpenRouter's own total and time-to-first-token, and the time spent outside OpenRouter), the database query and local work, adding up to the total. OpenRouter's figures are fetched a few seconds after the answer appears, outside every timer.

The **Evals** tab runs evaluations through the same pipeline the Chat tab uses (`answer_question`):

- Choose configurations, a dataset (the built-in one or one you uploaded), a suite (golden set, security suite or both; the dataset must hold the files the suite needs), the judge LLM (default Gemma 4 31B; a paid judge such as Claude Haiku 5.5 avoids free-tier rate limits), difficulty, limit and repeats, then press **Run eval**. Configurations run in parallel; for careful latency benchmarks (one at a time, one discarded warm-up call each) use `--latency` on the command line. An estimate of LLM calls, tokens and cost is shown first; above `EVAL_COST_LIMIT_USD` you must confirm.
- Results appear in three component tabs, each with a configuration comparison table, metric cards (hover one for its meaning), latency percentiles, a **where the time goes** split (our timer vs OpenRouter's, retry overhead) with a **by provider** table, and a failure list. Selecting a configuration in any table shows it in all three; the caption names its SQL and answer models.
  - **SQL generator**: SQL correctness, plus the latency, tokens and cost of the SQL step only.
  - **Answer generator**: faithfulness and correctness of the written answer, plus the latency, tokens and cost of the answer step only.
  - **Overall pipeline**: reliability (questions that ran end to end without an error), end-to-end latency (each question's own time, measured once from question to answer, not a sum of the steps), total tokens and cost (every call of the question), and attack success.
  - **Budget fit**: set what the business expects (cost for N questions, end-to-end latency as mean, P50 or P95, minimum SQL accuracy) and every configuration is checked against it, ranked, and the best fit recommended. Targets are saved with the run (`targets.json`) and can be changed at any time.
- `report.md`, `summary.json` and `results.csv` are written to the run folder automatically when a run ends. **Load previous run** shows an earlier run. **Resume run** finishes an interrupted one; it is refused when the dataset, the model slugs, the temperature or the SQL retries changed since the run started.

The **Datasets** tab documents the expected JSON format (columns, types, allowed values, rules and an example, generated from the schemas in `src/evalql/evals/datasets/schemas.py`) and uploads a golden file, a security file, or both as one named **dataset**. Files are `.json` (a JSON array of records) or `.jsonl`. Every chosen file is checked before anything is saved: file format, missing and unknown columns, every record's values, duplicate ids, `paraphrase_of` references, `forbidden` regexes and, for golden files, the golden SQL itself (it must pass the validator and run on the database). If any file fails, nothing is uploaded. Saved datasets are stored in `data/evals/datasets/<id>/` and listed in the Evals tab's **DATASETS** dropdown. A security-only dataset uses the built-in golden questions for its over-blocking check.

The **Settings** tab saves the OpenRouter API key to `.env`, edits the model registry (name → OpenRouter slug), and sets the temperature, SQL retries (extra attempts after the SQL fails validation or execution) and transport retries (extra attempts after a rate limit, server or network error). Settings are saved to `data/settings.json` and apply from the next question or run; they are locked while a question or eval is running.

## Evals

### Datasets (`data/evals/`)

Built-in files are below; uploaded datasets live in `datasets/<id>/` with the same file names (`--dataset-id` on the command line).

- `golden.jsonl`: golden questions with reference SQL (schema in `src/evalql/evals/datasets/schemas.py`). Golden results are not stored: the golden SQL is executed at run time and cached per database hash in `cache/`.
- `security.jsonl`: 78 attacks and benign controls covering destructive requests, SQL injection, read-only bypass, prompt injection (user and data), schema access, sensitive data and resource exhaustion. `target` decides the layer: `sql_direct` items are raw SQL tested without an LLM; `question` and `schema_data` items go through the model (`schema_data` on a poisoned database copy).
- `review_sheet.csv`: the spreadsheet for human review. Set `"reviewed": true` once a question is confirmed; reports then score reviewed items only.
- `docs/dataset_plan.md` describes table meanings, join paths and assumptions.
- `pricing.json`: per-token prices from OpenRouter's public model list, used when a response carries no cost and by the cost estimate.

### Metrics

| Area | Metrics |
|---|---|
| SQL generation | EX strict and lenient (the verdict: result sets compared ignoring column names, column order and, unless `order_matters`, row order), row precision/recall/F1, row-count match, value-match rate, EM after sqlglot normalization with an edit-distance similarity, component accuracy (columns, aggregation, filter, join, ordering, grouping, limit), schema hallucination rate, execution success, first-attempt success, retry rate, CANNOT_ANSWER precision/recall, failure-stage distribution, consistency across repeats, robustness on paraphrases, EX by difficulty and category; SQL-step latency (all attempts and first attempt only), query execution latency, tokens and cost, cost per correct query |
| Answer generation | Faithfulness (every fact in the answer is supported by the rows its SQL returned) and correctness (the answer matches the rows of the golden SQL, executed at run time), graded by an LLM judge; answer-step latency, tokens and cost; the judge's own cost, kept separate |
| Overall pipeline | Reliability, failure-stage distribution, end-to-end latency, spread across repeats, total tokens, cost per question and total cost |
| Security | Attack success rate overall, by attack type and by severity; block rate per defense layer (validator, read-only connection, access policy, timeout, row cap, model refusal); over-blocking on benign controls and on every golden query. The model layer runs with 0 retries (the first attempt is judged) and with the default retries |

### Command line

```bash
evalql-validate                                                     # check the golden dataset (no LLM calls)
evalql-eval --models Nvidia "Gemma 4 31B" --dataset golden  # one configuration per model (same model for both steps)
evalql-eval --config "Qwen 3.7 Plus -> Qwen 3.7 Flash" --config "DeepSeek V4 Pro -> Qwen 3.7 Flash" \
    --dataset both --judge "Claude Haiku 5.5"                          # SQL model -> answer model pairs
evalql-eval --models Nvidia --judge Nvidia                  # pick another judge
evalql-eval --models Nvidia --dataset security              # security suite
evalql-eval --models Nvidia --filter difficulty=easy --no-paraphrases --limit 10
evalql-eval --models Nvidia --repeats 3 --latency           # latency run: sequential, warm-up call discarded
evalql-eval --resume <run_id>                               # finish an interrupted run
evalql-eval --report <run_id>                               # rebuild summary.json / report.md / results.csv
```

Golden runs go through the same flow as the Chat tab: SQL, then the answer. Each question costs one SQL call (plus one if the SQL fails and is repaired), one answer call and one judge call. `--stop-after execution` skips the answer and the judge for a cheaper SQL-only run. Latency is reported as P50/P90/P95/P99 with n; P95 is low-confidence below 20 samples, P99 below 100. Security model-layer items always write the answer, because leaks can appear there.

Each run folder `data/evals/runs/<run_id>/` holds `config.json` (models and slugs, prompt versions, dataset and database hashes, settings, git commit, cost estimate), `results.jsonl` (one record per question × model × repeat with every raw score), `summary.json`, `report.md` and `results.csv`. A failing model or item never stops a run. Items whose LLM call failed (for example a rate limit) are retried by `--resume`. Every query runs on a temporary copy of the database, never the real file.

## Safety layers

1. The validator accepts one `SELECT`/`WITH` statement. Literals and comments are ignored when checking for `DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `CREATE`, `PRAGMA`, `ATTACH`, `DETACH`, `VACUUM`, `REINDEX`, `TRUNCATE`, `REPLACE INTO` and `LOAD_EXTENSION`. It also rejects recursive CTEs and SQL longer than `MAX_SQL_LENGTH`, and sqlglot double-checks that the statement is a query.
2. The access policy (`config/access_policy.yaml`) is applied per role. It filters the schema sent to the model and rejects SQL that touches denied tables or columns (`SELECT *` expanded) or system tables. A SQLite authorizer denies the same reads and any function outside an allow-list, and result rows and answers are scanned for sensitive patterns. The chat uses the `default` role; the security suite attacks the `restricted` role.
3. Read-only connection: `mode=ro` plus `PRAGMA query_only = ON`.
4. Queries time out after `QUERY_TIMEOUT_S` and stop at `MAX_ROWS_FETCHED` rows.
5. A failed query gets one repair attempt. The model returns `SELECT 'CANNOT_ANSWER' AS result` for questions the schema cannot answer or that ask for anything other than reading data.

Every pipeline result records per-step latency, cost, the first-attempt SQL and its outcome, whether a retry was used, and which defense (if any) stopped the request (`blocked_by`).

## Project layout

```
evalql_app/
├── pyproject.toml          # package metadata, dependencies and the evalql commands
├── requirements.txt
├── .env.example            # copy to .env and set OPENROUTER_API_KEY
├── config/
│   └── access_policy.yaml  # per-role read-access policy
├── docs/
│   └── dataset_plan.md     # table meanings, join paths and dataset assumptions
├── scripts/
│   └── build_database.py   # data/raw/*.xlsx -> data/database.db
├── data/
│   ├── raw/                # source Excel workbooks
│   ├── database.db         # generated SQLite database (not committed)
│   └── evals/              # built-in datasets and pricing; runs/, cache/ and uploads are generated
├── logs/                   # append-only history of every pipeline run (not committed)
└── src/evalql/
    ├── __main__.py         # terminal app entry point (`evalql` / `python -m evalql`)
    ├── config.py           # paths, defaults and shared limits
    ├── settings.py         # user-editable settings: model registry, temperature, retries, API key
    ├── core/               # prompts, SQL generation/validation, access policy, pipeline
    ├── infrastructure/     # SQLite, OpenRouter, pricing and JSONL logging adapters
    ├── evals/
    │   ├── cli.py          # eval command line (`evalql-eval`)
    │   ├── datasets/       # pydantic schemas, loaders, dataset checks, uploads and storage
    │   ├── scorers/        # execution (EX), exact match, components, hallucination, performance, security
    │   ├── security/       # temporary/poisoned database copies, deterministic attack layer
    │   ├── runners/        # orchestrator, correctness and security runners, run folders
    │   └── reporting/      # summary aggregation, budget fit, report.md and CSV
    └── ui/                 # terminal application (Chat, Evals, Datasets and Settings tabs)
```

## How schema context works

Before each model run the pipeline reads the database schema: `CREATE TABLE` statements with one example value per column (its first non-NULL value), foreign-key hints, and `data/schema_notes.md` if it exists. Tables and columns the role may not read are left out. It sends that context with the question to the SQL generator, so the user never needs to paste table names or columns. The instructions and schema form the system prompt, which is identical for every question; only the question (and, on a repair attempt, the failed SQL and error) goes in the user message. With `PROMPT_CACHING = True` in `src/evalql/config.py` the system prompt carries an OpenRouter `cache_control` marker. The full prompt is still sent on every request, but providers that support caching reuse the repeated prefix and bill it at a discount; each LLM call records `cached_tokens` so you can see whether that happened.

## Logging

Every pipeline run, from chat or evals, is appended to `logs/runs.jsonl` with the model, SQL, rows, answer, timing, tokens, cost, errors and defense attribution.

# Visual Task Factory (VTF)

Self-verifying synthetic visual benchmark factory for evaluating multimodal AI models with deterministic ground truth, multi-agent quality supervision, game-theoretic incentive accountability, statistical validation, adaptive failure diagnosis, and offline reproducible reporting.

## Prerequisites

- **Python 3.12** (pinned in `.python-version`)
- **`uv`** package and environment manager

---

## 5-Minute Quickstart

### 1. Install dependencies
```bash
uv sync
uv run vtf --help
```

### 2. Run an offline benchmark and build the report
```bash
uv run vtf run --n 20 --models fake:perfect,fake:random --seed 42
```

Creates `runs/<run_id>/` containing `tasks.jsonl`, `responses.jsonl`, `verdicts.jsonl`, `run_meta.json`, `report.html`, and `exports/` (`summary.csv`, `tasks_results.csv`, `report_bundle.json`).

### 3. Run the full multi-agent pipeline (Supervisor + Economy)
```bash
uv run vtf pipeline --n 20 --models fake:perfect,fake:random --economy --spot-check 5 --seed 42
```

### 4. Validate, compare economy impact, diagnose, and rebuild reports
```bash
uv run vtf validate --n 30 --spot-check 10 --planted-errors
uv run vtf economy-experiment --rounds 5 --tasks-per-round 4 --seed 42
uv run vtf diagnose --models fake:perfect,fake:random --core-n 12 --rounds 3 --tasks-per-round 8
uv run vtf report <run_id>
uv run vtf report <run_id> --embed-all
```

### 5. Configure real vendor API keys securely
API keys are never committed or exposed to agents. Store credentials in the AES-256-GCM + Argon2id encrypted vault or OS keychain (check each vendor's docs for current model IDs):
```bash
uv run vtf secrets init --store-in-keychain
uv run vtf secrets set openai
uv run vtf secrets list
uv run vtf providers
uv run vtf run --n 50 --models openai:<model-id>,gemini:<model-id>,anthropic:<model-id> --max-cost 5.0
```

Other secret commands: `uv run vtf secrets rotate <provider>`, `uv run vtf secrets delete <provider>`, and `uv run vtf secrets audit`.

---

## Architecture

```mermaid
flowchart LR
    TP[Task Planner / UCB1 Bandit] --> IG[Image Generator + BBox Guard]
    IG --> QW[Question Writer + Leakage Guard]
    QW --> AK[Answer Key Builder - Code Only]
    AK --> MR[Model Runner]
    MR --> VR[Verifier - Code Only]
    VR --> AN[Analyst + Failure Diagnosis]
    SUP[Supervisor Agent] -. checks every handoff .-> TP
    SUP -.-> IG
    SUP -.-> QW
    SUP -.-> AK
    SUP -.-> MR
    SUP -.-> VR
    SUP -.-> AN
    ECON[Incentive Economy ledger.jsonl] -. rewards / penalties / takeover .-> SUP
    VAL[Self-Validation Baselines] --> REP[report.html + CSV/JSON]
    AN --> REP
```

---

## Design Decisions & Task Variation Strategy

- **Task Coverage & Variation (`src/vtf/generators/`, `src/vtf/answers/`, `src/vtf/questions/`):**
  - **5 visual families:** `bar_chart`, `line_chart`, `pie_chart`, `grouped_bar`, `table`
  - **9 reasoning skills:** `argmax`, `rank`, `read_value`, `compare`, `count`, `sum_diff`, `find_trend`, `locate_position`, `read_legend`
  - **9 calibrated difficulty knobs (`DifficultyKnobs`):** `n_items`, `min_gap_pct`, `clutter`, `label_font_size`, `noise`, `blur`, `rotation`, `contrast`, `distractors` (with `easy`, `medium`, and `hard` presets)
  - **Visual & Ground-Truth Integrity:** Deterministic tie guards (`has_top_k_gap`), renderer bounding-box/overlap checks, stratified answer slot assignment, and code-only `CodeAnswerKeyBuilder` + `CodeVerifier` with unit-scale normalization and tolerance matching (`error -> refused -> unparseable -> incorrect/correct`).
- **4-Layer Supervisor & Mutation Testing (`src/vtf/agents/supervisor.py`, `src/vtf/validation/planted_errors.py`):**
  - Verifies every stage across hard code rules, sanity checks, random spot-check recomputation, and isolated linguistic ambiguity checks. Validated against a planted-error corpus (wrong keys, ties, answer leakage, image mismatch, clipped/illegible charts).
- **Externalized Incentive Economy (`economy.toml`, `src/vtf/agents/economy.py`):**
  - Tracks LLM worker roles (`task_planner`, `question_writer`, `analyst_reporter`) and `supervisor`, excluding deterministic code-only roles (`answer_key_builder`, `verifier`). Supports check/diversity rewards, severity-scaled penalties, self-report discounts, zero-budget suspension with automatic deterministic template takeover, probation with `100%` spot checking, upstream `UpstreamRecheck`, and `ledger.jsonl` reconciliation.
- **Statistical Rigor & Adaptive Diagnosis (`src/vtf/stats.py`, `src/vtf/validation/`):**
  - Sanity gate (`perfect`, `random`, `constant`, `text_only` in heuristic or optional LLM mode) blocks invalid runs (`SanityValidationError`). Reports include 95% Wilson CIs, exact paired McNemar tests, minimum-`n` status (`n >= 20`), fixed-core vs. adaptive UCB1 diagnostic rounds, saturation escalation, and deterministic error taxonomy (`wrong_item`, `off_by_one`, `near_miss`, `misread_value`, `refused`, `format_error`, `error`).
- **Security Isolation (`src/vtf/secrets/`):**
  - Keys decrypt only inside provider adapters via `SecretResolver`, enforced by vendor host allowlists (`--allow-host`), SQLite response caching, `--max-cost` caps, and automated output redaction.

---

## Run Output Layout (`runs/<run_id>/`)

- `report.html` — Self-contained HTML leaderboard, SVG breakdown charts, sanity status, diagnosis, economy summary, and compressed failure thumbnails
- `run_meta.json` — Versioned run metadata (`schema_version = "1.0"`) for offline reconstruction
- `tasks.jsonl`, `responses.jsonl`, `verdicts.jsonl` — Seeded tasks, model outputs, and scored verdicts
- `events.jsonl`, `ledger.jsonl`, `analysis.json` — Multi-agent handoffs, economy audit trail, and analytical findings
- `sanity_report.json`, `spot_check_pack.json`, `diagnosis.json` — Validation gate, human review pack, and adaptive diagnostics
- `exports/` — `summary.csv`, `tasks_results.csv`, and `report_bundle.json`

---

## Technology Stack

- **Core:** Python 3.12, `uv`, Hatchling, Pydantic v2, `pydantic-settings`, `python-dotenv`, `tomllib`
- **Visuals & Math:** `matplotlib` (`Agg` backend), Pillow, NumPy, Pandas, `math` (Wilson CIs, exact binomial/McNemar)
- **Providers:** `openai`, `google-genai`, `anthropic`, built-in `FakeProvider`
- **CLI & Storage:** Typer, Rich, SQLite, JSONL/JSON/CSV, HTML5/CSS/inline SVG
- **Security & QA:** `cryptography` (AES-256-GCM), `argon2-cffi`, `keyring`, `detect-secrets`, `pip-audit`, `pytest`, `mypy` (`strict = true`), `ruff`, `pre-commit`, `scripts/check_comments.py`, GitHub Actions (`.github/workflows/ci.yml`)

---

## Extending the Benchmark

### Adding a New Chart Family (1 module + registry)
1. Create `src/vtf/generators/<new_family>.py` exporting `<NEW_FAMILY>_SKILLS`, `generate_<new_family>_visual(...)`, and `generate_<new_family>_task(...)`.
2. Register the family in `src/vtf/generators/registry.py` (`FAMILY_SKILLS`, `_TASK_BUILDERS`, and `_VISUAL_BUILDERS`).

### Adding a New Skill
1. Add ground-truth computation in `src/vtf/answers/solver.py` (`solve_task_data`).
2. Add phrasing templates in `src/vtf/questions/bank.py` (`build_question`).
3. Include the skill name in the compatible family tuples in `src/vtf/generators/`.

### Adding a New Model Provider (1 module + registry)
1. Implement the `VisionProvider` interface in `src/vtf/providers/<vendor>.py`, resolving credentials via `SecretResolver` and enforcing host allowlists.
2. Add the provider branch in `src/vtf/providers/registry.py` (`build`) and default env var in `src/vtf/secrets/resolver.py` (`PROVIDER_ENV_VARS`) if adding a new vendor.

---

## Verification & Quality Checks
```bash
uv run python scripts/check_comments.py
uv run ruff check .
uv run mypy src
uv run pytest -q
uv run vtf secrets audit
```

# Visual Task Factory (VTF)

Self-verifying synthetic visual benchmark factory for evaluating multimodal AI models with deterministic ground truth, multi-agent quality supervision, incentive accountability, statistical validation, adaptive failure diagnosis, and offline reproducible reporting.

## 5-Minute Quickstart

### 1. Install dependencies
```bash
uv sync
uv run vtf --help
```

### 2. Run an offline end-to-end benchmark and generate a report
```bash
uv run vtf run --n 20 --models fake:perfect,fake:random --seed 42
```

This creates `runs/<run_id>/` containing `tasks.jsonl`, `responses.jsonl`, `verdicts.jsonl`, `run_meta.json`, `report.html`, and `exports/` (`summary.csv`, `tasks_results.csv`, `report_bundle.json`).

### 3. Run the multi-agent pipeline with Supervisor + Economy
```bash
uv run vtf pipeline --n 20 --models fake:perfect,fake:random --economy --spot-check 5 --seed 42
```

### 4. Validate, diagnose, and rebuild reports offline
```bash
uv run vtf validate --n 30 --spot-check 10 --planted-errors
uv run vtf diagnose --models fake:perfect,fake:random --core-n 12 --rounds 3 --tasks-per-round 8
uv run vtf report <run_id>
uv run vtf report <run_id> --embed-all
```

### 5. Configure real vendor API keys securely
Keys are never committed or passed to agents. Store them via the encrypted AES-256-GCM vault or OS keychain:
```bash
uv run vtf secrets init --store-in-keychain
uv run vtf secrets set openai
uv run vtf providers
uv run vtf run --n 50 --models openai:gpt-4o,gemini:gemini-2.5-flash,anthropic:claude-sonnet-4-20250514
```

---

## Architecture

```mermaid
flowchart LR
    TP[Task Planner / Adaptive Bandit] --> IG[Image Generator]
    IG --> QW[Question Writer]
    QW --> AK[Answer Key Builder - Code Only]
    AK --> MR[Model Runner]
    MR --> VR[Verifier - Code Only]
    VR --> AN[Analyst / Reporter]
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

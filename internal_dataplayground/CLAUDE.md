# Life OS (internal_dataplayground)

Solo, self-hosted personal app plus data pipelines. Standing rules live in
`migration_docs/GOVERNANCE.md`; this file is the short version. Architecture
and schema knowledge starts at `knowledge/index.md` (read it before exploring).

## Stack
- Web: FastAPI, async SQLAlchemy 2.0 (asyncmy), Jinja2/HTMX, Python 3.12, `uvicorn main:app`
- DB: MariaDB 10.11, database `jobs`; Alembic for migrations
- Airflow 2.10.4 (LocalExecutor, Python 3.11 image), DAGs in `airflow/dags/<domain>/`
- `ml_service/` (embeddings, port 8001)
- LLM providers (Gemini, Groq, Cerebras, GitHub Models) go through `services/ai/`

## Commands
<!-- TODO(you): confirm or fix each line; I could not verify them from the files I saw. -->
- Start everything: `docker compose up -d`
- Migrate: `docker compose exec web alembic upgrade head`
- Regenerate schema knowledge: `docker compose exec web python scripts/gen_schema_knowledge.py`
- Check it is current (CI/pre-commit): same command with `--check`
- Mapper sanity check: `docker compose exec web python -c "import main; from sqlalchemy.orm import configure_mappers; configure_mappers()"`
- Tests: only `domains/medium/tests/` and `airflow/dags/medium/tests/` exist. TODO(you): the command (pytest?)

## Layout
- `domains/<name>/` — models.py, routers/, templates/, static/ (see `domains/CLAUDE.md`)
- `core/` — `base_model.py` (the one `Base`), `templating.py`, `model_registry.py`
- `services/` — `ai/` (provider layer), `airflow_service.py` (`trigger_airflow`)
- `routers/dashboard.py` — the only router allowed to import other domains' models
- `airflow/` — dags/, agents/, `dag_db.py` (see `airflow/CLAUDE.md`)
- `alembic/`, `migration_docs/`, `knowledge/`, `scripts/`
- Root `models.py` no longer exists. Import models from `domains.<name>.models`.
- Root `templates/` and `static/` still hold shared pieces (`base.html`, `base.js`, `base.css`);
  domain-specific files live under `domains/<name>/`.
- Not code; never search or read: `mariadb_data/`, `db_backups/`, `ml_model_cache/`,
  `airflow/logs/`, `__pycache__/`.
- `migration_docs/`: read only `GOVERNANCE.md` and `00_MASTER_INDEX.md`. `Work Orders/`
  and `Postmortem/` are history; open one only when asked.

## Hard rules
- Every ORM class inherits `core.base_model.Base`, never a new `DeclarativeBase`.
- Cross-domain `relationship()` uses string class names; never import another domain's models.py.
- Routers stay under 300 lines; split by responsibility before reaching 250.
- AI provider calls only via `services/ai/`; do not add another inline implementation.
- Routes: register literal-path routers before any `/{id}` catch-all router in `main.py`.
- Static mounts: each `/static/<domain>` mount goes before the general `/static` mount.
- New env var or secret: add it to every `docker-compose.yml` service that uses it,
  not only the one that owns it (GOVERNANCE §2.7).
- Secrets: `gcp_secrets.get_key()` checks env first, then GCP Secret Manager.

## Adding a domain
1. `domains/<name>/models.py` using `core.base_model.Base`
2. Add the name to `core/model_registry.py`
3. Add its `templates/` dir to the loader list in `core/templating.py`
4. Mount `/static/<domain>` in `main.py` before `/static`, then include its routers
5. Alembic migration; DAGs under `airflow/dags/<name>/`

## Privacy and secrets (hard limits)
- Never read, print or copy: `.env*`, `impactful-post-*.json`, `*.sql` backups, `mariadb_data/`.
  CLAUDE.md is advisory; the enforcing control is the PreToolUse hook in `.claude/`.
- Journal text (`content`, `gratitude`, `challenges`) is never sent to external AI.
- Treat these as sensitive and do not query or quote them unless asked: journal entries,
  finance transactions/accounts, `user_intent.health_notes`, workout body metrics.

## How to work here
- Default to read-only. Propose a plan before editing.
- Pre-existing bugs found along the way go in a Notes list; do not fix them inside
  an unrelated change (GOVERNANCE §4.5).
- Work orders use the ROLE / HARD BOUNDARIES / OUTPUT FORMAT template in GOVERNANCE §4.3.
- One domain per session; `/clear` between domains.
- Verify with a real run where possible. Mark anything you could not run as unverified.

## Known quirks (do not "fix" unasked)
- `datetime.utcnow` is used throughout and Pydantic schemas use the old `class Config`.
  Mass-changing either is a separate task.
- Some domains still have router files over the 300-line limit; see GOVERNANCE §1.2 and
  `migration_docs/00_MASTER_INDEX.md` for the tracked exceptions.

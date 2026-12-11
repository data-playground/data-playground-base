# airflow/ conventions

Loaded when working under `airflow/`. Root rules in `/CLAUDE.md` still apply.

## The boundary (absolute)
DAGs never import `models.py`, `database.py`, any router, or any service.
All DAG database access goes through `airflow/dag_db.py` raw SQL helpers.
The FastAPI side owns the ORM; Airflow talks to the same tables with plain SQL.

## DAGs
- Live in `airflow/dags/<domain>/` (blog, code_intel, jobs, journal, media, nba,
  soccer, medium). Subfolder depth does not matter to Airflow's discovery.
- `dag_id` is an explicit string literal. `trigger_airflow(dag_id, ...)` and the UI
  key on it, so never derive it from the file path.
- Imports use absolute container paths:
  `sys.path.insert(0, '/opt/airflow/project')` and `'/opt/airflow/project/airflow'`.
- Moving a DAG file needs no `docker-compose.yml` change (`./airflow/dags` is mounted whole).

## Agents (`airflow/agents/`)
- DAG-only modules live in `agents/jobs/` and `agents/media/`.
- Some agent modules are also imported by FastAPI routers (`recipe_agents.py`,
  `weekly_agents.py`, `blog_agents.py`). Moving one changes every consumer's import
  line in the same commit. Do not relocate them without a fresh consumer analysis.
- LLM calls go through `services/ai/providers/` (Gemini, Groq, Cerebras).
  `finance_upload.py`'s `google-genai` SDK call is a documented permanent exception.

## Unattended runs
- Scheduled DAGs use the free-tier provider APIs, not Claude. Never put `claude -p`
  or the Agent SDK in a DAG or cron job on a Pro subscription.

## Image
- `Dockerfile.airflow` sits on `apache/airflow:2.10.4-python3.11`. Do not install or
  upgrade `sqlalchemy` or `typing-extensions` there; Airflow pins its own.
  (Its comment also lists `requests` and `httpx`, but the file installs both. Ask
  before changing either way.)

## Secrets
- New env vars must be added to both `airflow-webserver` and `airflow-scheduler`
  in `docker-compose.yml` (and to `web` if a router also needs them).

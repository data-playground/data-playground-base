# Work Order #39 — Airflow Live Verification (DAG Parse, Moved Modules, Trigger Path)

*Every DAG-related work order so far was verified against stand-in `airflow` packages
because no sandbox had a running Airflow: WO#18 (13 DAGs moved), WO#31 (six agent
modules moved, five DAG import lines changed), WO#22 (13 header edits), plus new DAGs
from medium, soccer and NBA. WO#18 §4.6 and WO#21 §D.1 listed the live checks that were
never run. This work order runs them.*

---

## ROLE
You are a verification engineer with access to the real Airflow containers. You prove
that every DAG parses, every moved agent module resolves, and the FastAPI-to-Airflow
trigger path works. You change nothing unless a verification step fails for a reason
inside this work order's scope.

## HARD BOUNDARIES
- Parse-only verification is mandatory. **Triggering a DAG is optional and needs
  explicit owner approval per DAG** — job-scout, ATS, blog, and code-intel DAGs call
  paid or rate-limited external services.
- Do not trigger soccer or NBA DAGs; those are handled separately (parsing them is fine).
- Do not edit DAG files, agent modules, or `docker-compose.yml`. If a parse error is
  found, report it with the traceback.
- If you cannot reach a real Airflow instance, say so first, hand over the exact
  commands, and stop. Do not substitute stubs and call the result verified.

## HANDLING PRE-EXISTING BUGS DISCOVERED DURING VERIFICATION
1. Do NOT fix — out of scope by default.
2. Reproduce against the pre-change baseline to confirm it is not a regression.
3. Report under Notes with enough detail to file a ticket.
4. Mark the related criterion ⚠️, not ❌, with a one-line explanation.

## WORKING METHOD
Parse first, then static checks, then (only if approved) triggers. Quote output verbatim.

## OUTPUT FORMAT
1. Files created  2. Files moved  3. Files edited (expected: none)
4. Acceptance criteria results  5. Verbatim output  6. Notes

## ROLLBACK
Nothing is changed. If a DAG was triggered by mistake, report the run id.

---

## SCOPE
Read-only against the real stack: Airflow webserver/scheduler containers,
`airflow/dags/**`, `airflow/agents/**`, `airflow/dag_db.py`,
`services/airflow_service.py`, callers of `trigger_airflow(`, `git log`.

## STEPS
1. **Parse.** `airflow dags list` and `airflow dags list-import-errors`. Record the
   `life_os_*` DAG count against the number of DAG files on disk. Expect zero import
   errors.
2. **WO#31 specifics.** Confirm the five edited DAGs
   (`life_os_job_scout`, `life_os_job_scout_ats`, `life_os_staging_promoter`,
   `life_os_refresh_streaming_availability`, `life_os_daily_digest`) load, and that
   each imports from `agents.jobs.*` / `agents.media.*`. Confirm no remaining reference
   to the six old flat module paths:
   `grep -rnE "agents\.(job_agents|job_ats_agents|job_resume_context|job_dedup|job_scout_health|media_agents)\b" .`
3. **History.** `git log --follow` on each of the six moved agent modules and on one
   DAG per domain subfolder; confirm history spans the move.
4. **Trigger path (static).** Read `services/airflow_service.py` and every caller of
   `trigger_airflow(`. Confirm DAGs are addressed by `dag_id` only, never by file path.
   List every `dag_id` passed and confirm each exists in `airflow dags list`.
5. **Boundary grep (WO#31 §8.5).** Confirm no `models.py`, `database.py`, router, or
   FastAPI-side file imports anything under `airflow/agents/`, and that no DAG imports
   `models`, `database`, or any router. Report any DAG import of `services.*` as a
   finding (see Notes) — do not fix.
6. **Optional triggers (owner-approved only).** For each approved DAG, trigger once via
   the UI/API from the `web` container (this also exercises `AIRFLOW_SECRET_KEY`
   wiring end to end) and record the run state.
7. **Stale headers.** Confirm every DAG's first-line path comment matches its location
   (WO#22 Task 2), and that WO#31 produced no new stale paths.

## ACCEPTANCE CRITERIA
- [ ] `list-import-errors` output reported verbatim (empty is the pass condition).
- [ ] DAG count in Airflow equals DAG files on disk, or the difference is explained.
- [ ] Zero references to the six old agent module paths.
- [ ] `git log --follow` shows preserved history for the sampled files.
- [ ] Every `dag_id` used by FastAPI exists in Airflow.
- [ ] Boundary grep results reported; any DAG-to-`services.*` import listed.
- [ ] Any triggered run is listed with owner approval noted.

## Notes to include
`life_os_weekly_synthesis.py` imports `services.ai` directly (WO#13 Step 6), and agents
imported by DAGs import `services.ai` too, which sits uneasily with the absolute "DAGs
never import services/" rule in GOVERNANCE §2.2. List every instance. WO#46 asks the
owner to decide the rule; this work order only reports.

## For the next work order (not part of this one)
WO#45 scopes the remaining agent-module tiers; this work order's results are its input.

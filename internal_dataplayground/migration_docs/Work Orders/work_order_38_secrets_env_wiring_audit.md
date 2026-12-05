# Work Order #38 — Secrets & Environment-Variable Wiring Audit

*WO#35 found `AIRFLOW_SECRET_KEY` missing from the `web` service, which silently
broke every Airflow-trigger feature for months. GOVERNANCE §2.7 now says to check this
for every integration. Nobody has audited the whole app against that rule. This does it
once, systematically.*

---

## ROLE
You are an infrastructure auditor. You build a complete map of which environment
variables each piece of code needs, and which `docker-compose.yml` services supply
them. You fix omissions by adding variable **names** to compose environment blocks.
You never read, print, store, or commit secret values.

## HARD BOUNDARIES
- Edit only: `docker-compose.yml` (environment blocks — add pass-through names),
  `.env.example` (names and placeholders only).
- Never output a secret value. If a command would print one, redact it. Never edit
  `.env`. Never commit one.
- No renaming of existing variables, no change to `gcp_secrets.py` behavior, no change
  to volumes/ports/images/commands.
- Do not "fix" a variable that is read but intentionally absent (e.g. an optional
  feature toggle) — report it as optional.

## HANDLING PRE-EXISTING BUGS DISCOVERED DURING VERIFICATION
1. Do NOT fix — out of scope by default (except missing compose pass-throughs, below).
2. Reproduce against the pre-change baseline to confirm it is not a regression.
3. Report under Notes with enough detail to file a ticket.
4. Mark the related criterion ⚠️, not ❌, with a one-line explanation.

## WORKING METHOD
Build the matrix first, edit last. Distinguish *code reads it* from *a service actually
runs that code* — a DAG's code runs in the Airflow containers, a router's in `web`.

## OUTPUT FORMAT
1. Files created  2. Files moved  3. Files edited (path — description)
4. Acceptance criteria results  5. The matrix  6. Notes

## ROLLBACK
`git checkout docker-compose.yml .env.example`.

---

## SCOPE
Edit: `docker-compose.yml`, `.env.example`.
Read-only: all `*.py` under `domains/`, `services/`, `core/`, `routers/`,
`airflow/`, `database.py`, `gcp_secrets.py`, `main.py`, `Dockerfile*`.

## STEPS
1. **Enumerate reads.** Grep for `os.environ`, `os.getenv`, `environ.get`,
   `gcp_secrets.get_key(`, and `get_provider_key(`. Record variable name, file, and
   whether it is a hard requirement (raises if missing) or optional/defaulted.
   Include pydantic `Settings` fields in `database.py`.
2. **Classify the runtime.** For each read, determine which container executes it:
   `web` (FastAPI code), `airflow-*` (DAGs, `airflow/agents`, `airflow/dag_db.py`), or
   both (shared modules such as `services/ai/` imported from both sides).
3. **Read compose.** For every service, list the variables in `environment:` and
   `env_file:`.
4. **Matrix.** Rows = variables; columns = each service; cell = supplied / missing /
   n-a; plus a "needed by" column naming the consuming code. Include
   `AIRFLOW_SECRET_KEY` and the provider keys (`GEMINI_API`, `GROQ_API`,
   `CEREBRAS_API`), GitHub and TMDB credentials, `MEDIA_RECOMMEND_AI`, and database
   credentials as seed rows, but let Step 1 define the real list.
5. **Check `gcp_secrets.get_key()` fallback.** For each hard-required variable, record
   what happens when the env var is absent (Secret Manager fallback? error? `None`?).
   An absent variable that silently becomes `None` is a finding.
6. **Fix omissions.** Add missing pass-through names to the right service blocks, and
   add the names to `.env.example`.
7. **Prove it without secrets.** For each service run a name-only check, e.g.
   `docker compose exec <svc> sh -c 'test -n "$VAR" && echo set || echo MISSING'`
   for every variable that service needs. Report set/MISSING only.

## ACCEPTANCE CRITERIA
- [ ] Matrix delivered covering every variable read anywhere in the repo.
- [ ] Every missing pass-through either added or listed as intentional/optional, with
  the reason.
- [ ] Name-only verification run per service (or ⚠️ with the exact commands for the owner).
- [ ] No secret value appears in the report, diff, or `.env.example`.
- [ ] Diff touches only the two permitted files.

## For the next work order (not part of this one)
WO#46 can cite this matrix when amending GOVERNANCE §2.7 if the audit finds a
recurring pattern.

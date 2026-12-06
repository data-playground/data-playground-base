# Work Order #48 — Align Jobs ORM Models to the Live Schema (No DB Change)

*Ticket B from WO#36. `alembic check` reports three model-vs-database
disagreements in the jobs domain where the database is the intended state:
`application_logs.status` (ENUM member order), `application_logs.job_id` and
`linkedin_jobs.ID` (BigInteger in the model, INTEGER live).*

---

## ROLE
You are a refactoring engineer, not a feature builder. You change model
declarations so they describe the database as it already is. You do not touch the
database, create migrations, or change behavior.

## HARD BOUNDARIES
- Only edit `domains/jobs/models.py`.
- Never create, edit, apply, or delete an Alembic migration. No SQL against the DB.
- Do not touch `Job.job_id` (BigInteger, live is BIGINT and matches), `ApplicationLog.id`,
  or anything in the Ticket A list (nullability, missing indexes, `transactions`).
- Do not remove or rename any enum member; only reorder.
- If any code, template, or DAG depends on the *iteration order* of `ApplicationStatus`
  (dropdowns, pipeline columns), STOP and report before reordering.
- If instructions conflict with actual code found, STOP and report.

## HANDLING PRE-EXISTING BUGS DISCOVERED DURING VERIFICATION
1. Do NOT fix — out of scope by default.
2. Reproduce against the pre-change baseline to confirm it is not a regression.
3. Report under Notes with enough detail to file a ticket.
4. Mark the related criterion ⚠️, not ❌, with a one-line explanation.

## WORKING METHOD
Execute in order; verify after each behavior-relevant step. Run Alembic and Python
inside the `life_os_web` container (`cd /app`); run `git` on the host. Quote command
output verbatim. State any substitution explicitly and mark ⚠️.

## OUTPUT FORMAT
1. Files created  2. Files moved  3. Files edited (path — description)
4. Acceptance criteria results (✅/❌/⚠️)  5. Verbatim command output  6. Notes

## ROLLBACK
`git checkout domains/jobs/models.py` (or `git revert <commit>`).

---

## SCOPE
Edit: `domains/jobs/models.py`.
Read-only: everything else, including `airflow/` (grep only), `templates/`,
`domains/jobs/routers/`, `alembic/versions/b80965cfe3ab_add_closed_to_application_status.py`.

## STEPS
1. **Baseline.** In the container:
   `alembic check 2>&1 | grep Detected | sort > /tmp/before_B.txt`. Do not restart
   the container before the final diff (the file lives in `/tmp`).
2. **Order-dependence audit (read-only).** From the repo root grep for
   `ApplicationStatus` across `domains/`, `routers/`, `templates/`, `airflow/`. For
   each hit, record whether it iterates the enum (`for s in ApplicationStatus`,
   `list(ApplicationStatus)`, Jinja loops over it, `.__members__`) or only
   references named members. If any iteration drives UI order or logic, STOP.
3. **Reorder `ApplicationStatus`** to exactly: `APPLIED, PHONE_SCREEN, INTERVIEWING,
   TECHNICAL_ASSESSMENT, REJECTED, OFFER, CLOSED`. Member names and values unchanged.
   Update the class docstring if it claims "order reflects the typical progression".
4. **Change `Job.ID` and `ApplicationLog.job_id` to `Integer`** (the live columns are
   INTEGER(11)). `ApplicationLog.job_id` keeps its `ForeignKey("linkedin_jobs.ID")`.
   Both must change together.
5. **Verify** (container): `import database; configure_mappers()` prints 60 tables;
   `alembic heads` shows one head; then
   `alembic check 2>&1 | grep Detected | sort > /tmp/after_B.txt` and
   `diff /tmp/before_B.txt /tmp/after_B.txt`.
6. **Smoke test:** load `/jobs` and the ATS log page; log a status change on a test job.
   If you cannot run the app, mark ⚠️ and say so.

## ACCEPTANCE CRITERIA
- [ ] Audit result reported: no code depends on `ApplicationStatus` iteration order
      (or work stopped and reported).
- [ ] The diff between before/after removes exactly three lines
      (`application_logs.job_id`, `application_logs.status`, `linkedin_jobs.ID`) and
      adds none.
- [ ] No `add_table`/`remove_table` lines; one head; 60 tables.
- [ ] No migration created or edited; only `domains/jobs/models.py` changed.
- [ ] Jobs and ATS pages load and a status log succeeds (or ⚠️ with reason).

## For the next work order (not part of this one)
WO#49 will quiet the remaining noise; WO#50 handles the real schema gaps.

# Work Order #37 — Pending Migration Readiness (Jobs, Recipes, Medium)

*Three schema items have sat "declared in the ORM, not confirmed in the live DB" for a
long time: the Jobs `UniqueConstraint` + two `Index` declarations (WO#3 §9), the Recipes
`needs_review` column (WO#7 Part B), and Medium's four migrations (WO#35). Some may
already be applied — WO#34's addendum shows the owner's DB at a head that chains
through `m3d1um_d0ma1n004`, which implies Medium is applied. This work order finds out
what is true, then prepares only what is missing.*

---

## ROLE
You are a careful database-change engineer. You determine the real state of three
schema items and prepare whatever is missing — migrations, pre-checks, a runbook.
**You do not apply anything to the production database.** The owner runs the runbook.

## HARD BOUNDARIES
- Never run `alembic upgrade`/`downgrade` or DDL against the production database.
  Read-only queries (`SHOW`, `SELECT`, `alembic heads/history/current`) are fine.
- Soccer and NBA migrations/schema are handled separately — do not touch, reorder, or
  rebase them. If several heads exist, STOP and report.
- Never edit an applied migration. New migrations use the repo's revision-id style, a
  `down_revision` equal to the single head **at the moment you write it**, and the
  standard "verify via `alembic heads` before applying" docstring warning.
- If the Jobs duplicate-check query returns rows, STOP: resolving duplicate postings is
  an owner decision.
- Do not change any model's declared schema. If a model and the database disagree,
  report which is right; do not pick for the owner.

## HANDLING PRE-EXISTING BUGS DISCOVERED DURING VERIFICATION
1. Do NOT fix — out of scope by default.
2. Reproduce against the pre-change baseline to confirm it is not a regression.
3. Report under Notes with enough detail to file a ticket.
4. Mark the related criterion ⚠️, not ❌, with a one-line explanation.

## WORKING METHOD
Establish state first (Step 1), then prepare only the delta. If you lack real DB
access, produce the exact read-only queries for the owner to run, and stop.

## OUTPUT FORMAT
1. Files created (migrations, runbook)  2. Files moved  3. Files edited
4. Acceptance criteria results  5. State table (item × applied? × evidence)  6. Notes

## ROLLBACK
Delete any new migration file you created (none is applied). No database change was made.

---

## SCOPE
Create (conditionally): new files under `alembic/versions/`;
`migration_docs/runbooks/WO37_pending_migrations_runbook.md`.
Read-only: `domains/jobs/models.py`, `domains/recipes/models.py`,
`domains/medium/models.py`, `alembic/versions/`, live DB (read-only).

## STEPS
1. **Chain state.** `alembic heads`, `alembic current`, `alembic history -i` (last ~15).
   Confirm exactly one head, that the DB is stamped at it, and that `m3d1um_d0ma1n001`
   through `m3d1um_d0ma1n004` appear in the applied chain.
2. **Jobs.** In `domains/jobs/models.py` find the declared
   `UniqueConstraint("source","external_ref", name="uq_linkedin_jobs_source_external_ref")`,
   `Index("ix_linkedin_jobs_fit_score_id","fit_score","ID")`, and
   `Index("ix_linkedin_jobs_search_date","search_date")`. Run `SHOW INDEX FROM
   linkedin_jobs` and record which exist (an equivalent may exist under another name).
   Run the duplicate pre-check:
   ```sql
   SELECT source, external_ref, COUNT(*) FROM linkedin_jobs
   WHERE external_ref IS NOT NULL
   GROUP BY source, external_ref HAVING COUNT(*) > 1;
   ```
   Then grep `alembic/versions/` for any migration already creating these.
3. **Recipes.** `SHOW COLUMNS FROM recipe_ingredients LIKE 'needs_review'`; grep
   `alembic/versions/` for `needs_review`. Cases: column exists + migration exists
   (done); exists without a migration (report — the chain is out of sync with the DB);
   absent (prepare a migration, `NOT NULL` with a server default of false so existing
   rows are valid).
4. **Medium.** `SHOW COLUMNS` on `medium_articles`: `raw_item`, `content_html`,
   `summary` must be `mediumtext`; `thumbnail_url` must exist as nullable
   `varchar(1000)`; both medium tables must exist.
5. **Prepare the delta only.** For each missing item, write one new migration per
   concern (do not bundle Jobs and Recipes). Compile-check (`python -m py_compile`) and,
   if a scratch database is available, test upgrade/downgrade there — never in prod.
6. **Runbook.** Order of application; a `mysqldump` of each affected table first; the
   duplicate pre-check for Jobs; verification queries; the downgrade path; and a note on
   index-build time for `linkedin_jobs`.
7. **Owner gate.** End by listing exactly what the owner must run and approve.

## ACCEPTANCE CRITERIA
- [ ] State table complete, each row backed by quoted command output.
- [ ] Single alembic head confirmed (or STOP reported).
- [ ] New migrations exist only for items proven missing; none for applied items.
- [ ] No migration or DDL was applied by you.
- [ ] Runbook includes backup, pre-check, apply order, verification, and rollback.
- [ ] Soccer/NBA migrations untouched (confirm via `git diff --stat`).

## For the next work order (not part of this one)
WO#47 Step 6 depends on the Medium row of the state table.

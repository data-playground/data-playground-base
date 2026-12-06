# Work Order #50 — Reconcile Live Schema Gaps (finance, jobs, medium)

*Ticket A from WO#36. Depends on WO#48 and WO#49 being applied so `alembic check`
output is limited to these items.*

---

## ROLE
You are a database migration engineer. Work is minimal, reversible, and verified
against a restored backup first. You do not change application behavior beyond what
the migration requires, and you stop at every decision that needs the owner.

## HARD BOUNDARIES
- Create exactly one migration file. Edit no models (the models already describe the
  target state) and no other files except as listed in SCOPE.
- Take a dump and prove it restores BEFORE any DDL. Never run the migration on the
  production database first.
- Do not drop `transactions.category` or its index until Step 4's evidence is reported
  and the owner approves.
- Do not add server defaults to "make NOT NULL easy": the models declare none, and
  that would create new drift.
- Do not touch soccer/NBA, Ticket B, or the other undeclared indexes (Ticket C).
- Pause DAGs `life_os_job_scout`, `life_os_job_scout_ats`, `life_os_staging_promoter`
  and `life_os_medium_ingest` while migrating.
- If any pre-check returns rows needing a business decision, STOP and ask the owner.

## HANDLING PRE-EXISTING BUGS DISCOVERED DURING VERIFICATION
1. Do NOT fix — out of scope by default.
2. Reproduce against the pre-change baseline to confirm it is not a regression.
3. Report under Notes with enough detail to file a ticket.
4. Mark the related criterion ⚠️, not ❌, with a one-line explanation.

## WORKING METHOD
Execute in order. Run Alembic/Python/SQL in the container or DB client; `git` on the
host. Quote output verbatim. Mark substitutions ⚠️. Every `down_revision` must be
verified with `alembic heads` first (this project's head has drifted before).

## OUTPUT FORMAT
1. Files created  2. Files moved  3. Files edited (path — description)
4. Acceptance criteria results (✅/❌/⚠️)  5. Verbatim command output  6. Notes

## ROLLBACK
`alembic downgrade -1` on the restored-backup copy for testing; in production,
restore the dump taken in Step 1 (downgrade restores schema, not backfilled data).

---

## SCOPE
Create: `alembic/versions/<new>_reconcile_live_schema_gaps.py`.
Read-only: `domains/*/models.py`, `airflow/` (grep), all routers and templates.
Needs from owner: DB access, dump location, disk space for rebuilding `linkedin_jobs`.

## STEPS
1. **Backup.** `mariadb-dump` the `jobs` database; restore it into a scratch database
   and run `SELECT COUNT(*)` on `linkedin_jobs`, `transactions`, `medium_articles`
   to prove the dump is good. Record `SHOW CREATE TABLE` for those three tables.
2. **Baseline.** `alembic heads` (one head, expect `nb4_dr0pd34db0x001` or later);
   `alembic check 2>&1 | grep Detected | sort > /tmp/before_A.txt`.
3. **Pre-checks (read-only), report all results:**
   ```sql
   SELECT COUNT(*) FROM linkedin_jobs WHERE job_title IS NULL;
   SELECT COUNT(*) FROM linkedin_jobs WHERE remote IS NULL;
   SELECT COUNT(*) FROM linkedin_jobs WHERE fit_score IS NULL;
   SELECT COUNT(*) FROM linkedin_jobs WHERE search_date IS NULL;
   SELECT COUNT(*) FROM medium_articles WHERE tags IS NULL;
   SELECT COUNT(*) FROM transactions WHERE category_id IS NULL;
   SELECT category, COUNT(*) FROM transactions WHERE category_id IS NULL GROUP BY category;
   SHOW INDEX FROM linkedin_jobs;
   SHOW INDEX FROM transactions;
   ```
   Ask the owner what each non-zero NULL count should become (e.g. `remote`→0,
   `fit_score`→0, `search_date`→`post_date` or today, `job_title`→placeholder or delete
   rows, `tags`→`'[]'`). For `transactions`, rows with NULL `category_id` need a
   mapping from the old `category` string before the column can go.
4. **Writer audit (read-only, report evidence).** Grep `airflow/` and `domains/` for
   `INSERT INTO linkedin_jobs`, `INSERT INTO medium_articles`, `INSERT INTO
   transactions` and for any raw-SQL read of `transactions.category`. For each
   `linkedin_jobs`/`medium_articles` writer, confirm it always supplies the columns
   being made NOT NULL; otherwise tightening will break that DAG, so STOP. For
   `transactions.category`, list every consumer found (or state none found).
5. **Write the migration** (after owner decisions):
   - `upgrade()`: backfill with the approved `UPDATE`s; for `medium_articles.tags`,
     use `alter_column(..., existing_type=sa.JSON(), nullable=False)` and compare
     `SHOW CREATE TABLE` before/after to ensure the JSON CHECK is preserved;
     `alter_column` NOT NULL on `linkedin_jobs.job_title`, `remote`, `fit_score`,
     `search_date`; `create_index` `ix_linkedin_jobs_fit_score_id` on
     `['fit_score','ID']` and `ix_linkedin_jobs_search_date` on `['search_date']`;
     for `transactions`, create `ix_transactions_category_id` FIRST, then drop
     `idx_transactions_category_id` (the FK needs an index at all times), then, only if
     approved after Step 4, `drop_column('transactions','category')`.
   - `downgrade()`: reverse in the opposite order. Re-add `transactions.category` as
     `String(100) NOT NULL DEFAULT 'Other'`, loosen the NOT NULLs, drop the new
     indexes. State in the docstring that backfilled data is not restored.
   - Docstring: the `alembic heads` verification note used by recent migrations, plus
     the disk/lock caveat for rebuilding `linkedin_jobs`.
6. **Rehearse** on the scratch restore: `alembic upgrade head`, run `alembic check`,
   then `alembic downgrade -1` and `upgrade head` again. Report timings.
7. **Apply to production** only after owner approval; DAGs paused. Run
   `alembic upgrade head`, then `alembic check`, then unpause DAGs.
8. **Smoke test:** `/jobs`, `/finance` (ledger and upload), `/medium`; trigger one
   Job Scout run and one Medium ingest and confirm they write rows.

## ACCEPTANCE CRITERIA
- [ ] Dump taken and restore verified.
- [ ] Pre-check counts and owner decisions recorded.
- [ ] Writer audit shows no DAG or router writes NULL into a tightened column and
      nothing reads `transactions.category` (or the drop was deferred ⚠️).
- [ ] Rehearsal upgrade/downgrade/upgrade succeeded on the scratch copy.
- [ ] After production upgrade, `alembic check` no longer lists: the four
      `linkedin_jobs` NOT NULLs, `medium_articles.tags`, the two added `linkedin_jobs`
      indexes, `ix_transactions_category_id`, `transactions.category`.
- [ ] One head; 60 tables; DAG runs after unpause write rows successfully.
- [ ] Exactly one migration file created; no model edits.

## For the next work order (not part of this one)
Ticket C steps 2–4: declare the remaining undeclared indexes per domain, then remove
the WO#49 guard and upgrade WO#40's guard test to "zero drift".

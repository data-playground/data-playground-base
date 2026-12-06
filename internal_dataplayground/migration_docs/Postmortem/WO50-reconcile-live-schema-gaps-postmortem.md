# WO#50 Postmortem: Reconcile Live Schema Gaps (finance, jobs, medium)

*Executed 2026-12-06. Branch `wo50-reconcile-schema-gaps`, merged fast-forward to `main` as `1e1edae` and pushed (`0161d05..1e1edae`, which also carried WO#49's `0f35226`).*

## Summary

WO#50 closed the nine schema-drift items that `alembic check` still reported after WO#48 and WO#49: four `linkedin_jobs` NOT NULLs, `medium_articles.tags` NOT NULL, two missing `linkedin_jobs` indexes, `ix_transactions_category_id`, and the legacy `transactions.category` column. A single migration, `r3c0nc1l3_g4ps001`, fixed all of them. `alembic check` now reports "No new upgrade operations detected", there is one head, and the database has 61 tables (60 excluding `alembic_version`).

Outcome: success, with no data loss, no rollback, and about 28 seconds of DDL on production.

## Timeline

| Step | Result |
| --- | --- |
| 0. Setup | Branch created; container confirmed to see host edits (`core.model_registry` count = 1) |
| 1. Backup | Dump taken, copied to `~/backups/`, ends with `-- Dump completed`; `SHOW CREATE TABLE` saved for the three tables |
| 2. Baseline | One head (`nb4_dr0pd34db0x001`); `before_A.txt` held exactly the 9 expected lines |
| 3. Pre-checks | Every NULL count was 0, and no `transactions` row had a NULL `category_id` |
| 4. Writer audit | All writers cleared (details below) |
| 5. Migration | Written and installed |
| 6. Rehearsal | Upgrade, downgrade, re-upgrade passed on a throwaway MariaDB |
| 7. Production | Fresh dump with DAGs paused, then `alembic upgrade head` |
| 8. Verification | `alembic check` clean, one head, 61 tables, medium ingest wrote new rows |

## Files

**Created:** `alembic/versions/r3c0nc1l3_g4ps001_reconcile_live_schema_gaps.py` (131 lines).

**Moved:** none. **Edited:** none. No model, router, template or `env.py` changes.

## What the migration does

- Guard: before changing anything, `upgrade()` counts NULLs in each column it tightens and raises `RuntimeError` naming them if any exist. It is skipped in offline (`--sql`) mode.
- `linkedin_jobs`: `job_title`, `remote`, `fit_score` and `search_date` become NOT NULL. Each `alter_column` passes `existing_type` and `existing_server_default=None`.
- `medium_articles.tags`: NOT NULL via `existing_type=sa.JSON()`; the `json_valid` CHECK was confirmed intact afterwards.
- Indexes: `ix_linkedin_jobs_fit_score_id` on `(fit_score, ID)`, `ix_linkedin_jobs_search_date`, and `ix_transactions_category_id`.
- `transactions`: the new `category_id` index is created before the legacy `idx_transactions_category_id` is dropped (the FK needs an index at all times), then the `category` column is dropped.
- `downgrade()` reverses all of it and repopulates `transactions.category` from `categories.name`, falling back to `'Other'`.

## Evidence

**Pre-checks (2026-12-06):** `job_title`, `remote`, `fit_score`, `search_date`, `tags` NULL counts and `transactions.category_id` NULL count were all 0. `SHOW INDEX` confirmed the legacy index name `idx_transactions_category_id` and showed no existing `linkedin_jobs` indexes beyond the primary key, the unique constraint and `ix_linkedin_jobs_source`.

**Writer audit:**

- `life_os_job_scout.py`, `life_os_job_scout_ats.py` and `life_os_staging_promoter.py` build their column lists dynamically, so the grep could not prove anything on its own. Reading them showed each supplies `job_title`, `remote`, `fit_score` and `search_date` explicitly. `fit_score` and `remote` come from the AI analysis, and rows without analysis are skipped, never inserted.
- `life_os_medium_ingest.py` always writes `tags` as `json.dumps(a.tags)`.
- `../jobs/linkedin_scraper.py` also inserts into `linkedin_jobs`. It sits outside `internal_dataplayground`, was not in the work order, and was found only because the grep ran from the repo root. It supplies all four columns. Nothing in the repo (imports, compose, scripts) references it, and the user's crontab has no entry.
- No raw-SQL reader of `transactions.category` exists. The ledger and summary templates use the `Transaction.category` property backed by `category_id`.

**Rehearsal** (restored dump: 3,856 `linkedin_jobs`, 554 `transactions`, 1,578 `medium_articles`):

| Operation | Time |
| --- | --- |
| `upgrade head` | 35.3 s |
| `check` | "No new upgrade operations detected" |
| `downgrade -1` | 24.4 s |
| `upgrade head` | 26.4 s |

Production `upgrade head` took 28.3 s. The only warnings were asyncmy's "Duplicate index" notices, which are expected while the old and new `category_id` indexes briefly coexist.

**Post-upgrade:** `alembic check` clean; `alembic heads` gives `r3c0nc1l3_g4ps001 (head)`; 61 tables; `MAX(fetched_at)` on `medium_articles` moved from `2026-12-06 06:00:04` to `22:08:58`, proving the medium write path against `tags NOT NULL`.

## Acceptance criteria

| Criterion | Result |
| --- | --- |
| `before_A.txt` = the 9 WO#49 lines; `after_A.txt` clean | ✅ |
| Dump taken and restore verified | ✅ |
| Pre-check counts and owner decisions recorded | ✅ (all zeros, so no backfill decisions arose) |
| Writer audit: nothing writes NULL into a tightened column; nothing reads `transactions.category` | ✅ |
| Rehearsal upgrade/downgrade/upgrade passed | ✅ |
| `alembic check` no longer lists the nine items | ✅ |
| One head; 60 tables | ✅ (61 including `alembic_version`) |
| DAG runs after unpause write rows | ⚠️ medium ingest verified live; the job scouts are switched off by design, so their write path was verified by reading code, not by a run |
| One migration file; no model edits | ✅ |

## Deviations from the work order

1. **Scratch rehearsal.** Step 6 said to rehearse on a `jobs_scratch` schema. `alembic/env.py` hardcodes the database name `jobs` and host `db`, and ignores `-x`, so that was impossible under the "no edits except the migration" boundary. We used a throwaway MariaDB container on its own Docker network with the alias `db`, restored the dump into a database named `jobs`, and ran Alembic from a one-off container on that network.
2. **No backfills.** Step 5 anticipated backfill `UPDATE`s. Because every pre-check returned zero, the draft's backfills were replaced by the NULL guard described above, which fails safe instead of rewriting data.
3. **`transactions.category` drop.** The work order made this conditional on Step 4 evidence and explicit owner approval. The evidence supported the drop, and the owner proceeded with it set on; the approval was implicit in running the migration rather than a separate recorded decision.
4. **Writer scope.** The audit was widened to `../jobs/linkedin_scraper.py`, outside `internal_dataplayground`.

## What went well

- Every pre-check was run before any DDL, which is why the migration could drop its backfills.
- The rehearsal ran against a real restore of production data, with timings recorded.
- Creating the new `category_id` index before dropping the old one kept the FK covered throughout.
- A fresh dump was taken after the DAGs were paused, so the rollback point was the true pre-migration state.
- The WO#48 operator rules (one command per paste, real values only, stage by explicit path, host-side baselines) prevented the problems that incident produced.

## What went wrong or was awkward

- **Work order flaws found in review:**
  - The `jobs_scratch` rehearsal could not work (above).
  - It did not say that MariaDB `MODIFY COLUMN` requires `existing_type`, and drops unspecified server defaults and comments.
  - It said "60 tables" without saying whether `alembic_version` counts.
- **File delivery.** The first draft migration lived in the chat, and a `cp` from `~/Downloads` failed because the file was never on the server. Delivering it as a `cat > ... <<'EOF'` command fixed this.
- **Premature backfills.** The first draft included placeholder backfills and two ownership flags that the pre-check results made unnecessary.
- **Scratch DB start-up.** The throwaway container needed about a minute before accepting connections, so the first `SELECT 1` failed with a socket error.
- **Smoke tests.** The browser checks of `/jobs`, `/finance` and `/medium` were reported as passing without per-page detail.

## Notes and follow-ups

- **Pre-existing, not a bug:** `MAX(search_date)` on `linkedin_jobs` was `2026-09-07` because the job scouts are off. No ticket needed unless they are re-enabled; if they are, they already supply every NOT NULL column.
- **Harmless warnings:** asyncmy "Duplicate index" notices during the index swap.
- **Ticket C:** declare the remaining undeclared indexes per domain, remove the WO#49 guard, and upgrade WO#40's guard test to "zero drift". The schema is now at zero drift, so this should be a small change.

## Proposed GOVERNANCE.md amendments

1. **§4.3 template, rehearsal method.** When `env.py` pins the database name and host, rehearse on a throwaway MariaDB container with network alias `db` rather than a scratch schema, and document the one-off Alembic invocation.
2. **§4.3 template, MariaDB column changes.** Any `alter_column` on MariaDB must pass `existing_type` and `existing_server_default` (taken from `SHOW CREATE TABLE`), or the MODIFY will fail or drop defaults.
3. **§4.3 template, writer audits.** Run the writer grep from the repository root, not just the project folder, and read every file whose INSERT builds its column list dynamically.
4. **Migration pattern.** Prefer a NULL guard that raises before changing anything over speculative backfills; add backfills only when a pre-check shows rows that need them.
5. **Conventions.** State whether table counts include `alembic_version`, and deliver files to the server as a heredoc command rather than a download.

## Rollback

`alembic downgrade -1` restores the schema and repopulates `transactions.category` from `categories.name`. For a full restore, use `~/backups/jobs_pre_wo50_final.sql` (taken 2026-12-06 22:06:10, with the DAGs paused). Retain it until you are confident, then archive it.

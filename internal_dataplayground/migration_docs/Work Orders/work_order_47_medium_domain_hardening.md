# Work Order #47 — Medium Domain Hardening

*WO#35 shipped `domains/medium/` but left four items open: three factually stale
docstrings in `models.py`, an unresolved decision about the all-or-nothing ingest
transaction (one oversized article rolled back an entire day's batch across four
sources), an end-to-end smoke test never confirmed after the `MEDIUMTEXT` fix, and some
visual QA. This work order closes them. It is owner-gated where a decision is needed.*

---

## ROLE
You are a maintenance engineer on a recently built domain. You correct documentation,
confirm real behavior, and — only if the owner chooses — change the ingest's failure
isolation. You do not add features.

## HARD BOUNDARIES
- No schema change and no migration. Migration state belongs to WO#37; here you only read it.
- **Never touch the GraphQL flank.** Nothing in this domain may call Medium's internal
  GraphQL endpoint or use browser-impersonation tooling. That was declined in WO#35 and
  stays declined.
- The DAGs keep using `dag_db.py` only; they never import `models.py`, `database.py`, or a
  router. The detect-source DAG stays Airflow-triggered (the owner rejected a pending-request
  table).
- Triggering `life_os_medium_ingest` calls real feeds; do it only with the owner's go-ahead
  and only if you have the live stack.
- Do not build the recommendation-ordering selector; that waits on the owner's own system.

## HANDLING PRE-EXISTING BUGS DISCOVERED DURING VERIFICATION
1. Do NOT fix — out of scope by default.
2. Reproduce against the pre-change baseline to confirm it is not a regression.
3. Report under Notes with enough detail to file a ticket.
4. Mark the related criterion ⚠️, not ❌, with a one-line explanation.

## WORKING METHOD
Docstrings and read-only checks first. Ask the owner the isolation question before
touching the DAG. Without the live stack, hand over exact commands and mark ⚠️.

## OUTPUT FORMAT
1. Files created  2. Files moved  3. Files edited (path — description)
4. Acceptance criteria results  5. Notes

## ROLLBACK
`git checkout` on edited files.

---

## SCOPE
Edit: `domains/medium/models.py` (docstrings only); conditionally
`airflow/dags/medium/life_os_medium_ingest.py` and its test file.
Read-only: `alembic/versions/` (medium revisions), live DB (read-only queries),
`domains/medium/rss_ingest.py`, medium templates and CSS.

## STEPS
1. **Docstrings (`models.py`).** Fix exactly three statements WO#35 §7.2 identified as
   wrong: (a) the module docstring saying article storage "is intentionally not modeled
   yet" (`MediumArticle` has existed since the first migration); (b) the `guid` note
   referring to "the eventual `dag_db.py`" (it exists and both DAGs use it); (c) the note
   "No thumbnail column yet" (`thumbnail_url` exists, added in `m3d1um_d0ma1n003`). Verify
   every other comment in the file against the code while there; report others, fix none.
2. **Migration state (read-only).** Using WO#37's results (or the same read-only
   commands), confirm `m3d1um_d0ma1n004` is applied: `raw_item`, `content_html`, `summary`
   are `mediumtext`, `thumbnail_url` exists. If not applied, stop this work order's
   runtime steps and point to WO#37.
3. **Data check (read-only).** Query `medium_feed_sources` for `custom_domain` rows whose
   `identifier` begins with `http://` or `https://` (leftover from the double-scheme bug).
   Report counts; do not edit data.
4. **Decision request (wait).** Ask the owner: keep the one-transaction-per-run upsert, or
   isolate failures per article (and per source)? Present the trade: isolation loses
   atomicity but one bad row stops costing a whole day's content (feeds only hold the ~10–25
   most recent items, so lost batches can be unrecoverable).
5. **If isolation is chosen.** In `_upsert_articles`, execute each article's
   `INSERT … ON DUPLICATE KEY UPDATE` so a failure is caught, logged with the article's guid
   and source, counted, and skipped; the task finishes and reports `{inserted, updated,
   failed}`; the task fails (non-zero) only if every article failed. Keep the same SQL and
   columns. Update the DAG test to cover: one failing row among good ones; all failing.
   If the owner keeps the current behavior, document that choice in the DAG docstring and
   make no code change.
6. **End-to-end smoke (needs live stack + owner go-ahead).** Trigger ingest once; confirm
   rows land for each active source and the settings page "Run Ingest" button path works;
   open `/medium` and each of the four view layouts.
7. **Visual QA (owner-assisted).** Confirm real cover images render at the CSS size with
   `object-fit: cover`, and that the placeholder appears when a thumbnail is missing.
8. **Lost batch.** Report whether the failed 2026-09-18 batch can still be recovered from
   the feeds' current windows; do not backfill beyond what the feeds still serve.

## ACCEPTANCE CRITERIA
- [ ] The three docstring statements corrected; diff touches comments only.
- [ ] Migration state confirmed from real evidence, or ⚠️ with pointer to WO#37.
- [ ] Data check counts reported; no rows edited.
- [ ] Owner's isolation decision recorded; if isolation was chosen, tests demonstrate both
  failure scenarios and the SQL is unchanged.
- [ ] Smoke test and visual QA done, or ⚠️ stating exactly what remains.
- [ ] No GraphQL, no schema change, no DAG boundary violation (grep the DAG imports).

## For the next work order (not part of this one)
The recommendation-ordering selector waits on the owner's recommendation work.

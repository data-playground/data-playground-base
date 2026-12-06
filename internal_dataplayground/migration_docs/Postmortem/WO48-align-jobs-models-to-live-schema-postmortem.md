# WO#48 Postmortem: Align Jobs ORM Models to the Live Schema

**Status:** Code change complete and verified at the schema level. The end-to-end status-log write path has **not** been exercised, because a separate, pre-existing front-end problem blocked the browser check (section 5).

**Method note:** The agent that produced this report could not run Docker, Alembic or git. The operator ran every command and pasted the output. All results below come from those pastes, not from direct execution.

---

## 1. Summary

`alembic check` reported three model-vs-DB disagreements in the jobs domain where the live database is the intended state. This work order edited only `domains/jobs/models.py` to match the DB. There was no schema change, migration or behavior change.

| Disagreement | Before (model) | After (model) | Live DB |
|---|---|---|---|
| `application_logs.status` ENUM member order | `...Rejected, Closed, Offer` | `...Rejected, Offer, Closed` | `...'Rejected','Offer','Closed'` |
| `application_logs.job_id` | `BigInteger` | `Integer` | `INTEGER(11)` |
| `linkedin_jobs.ID` | `BigInteger` | `Integer` | `INTEGER(11)` |

`alembic check` `Detected` lines went from **66 to 63**. The diff was exactly the three lines above, with nothing added.

## 2. Files

- **Created:** none
- **Moved:** none
- **Edited:** `internal_dataplayground/domains/jobs/models.py` (6 insertions, 4 deletions, 4 hunks):
  1. `ApplicationStatus` docstring: "Order reflects the typical progression..." replaced by a note that member order matches the live ENUM and must not be reordered without a migration.
  2. `ApplicationStatus` members reordered: `OFFER` now precedes `CLOSED`. Names and values unchanged.
  3. `Job.ID`: `BigInteger` -> `Integer`.
  4. `ApplicationLog.job_id`: `BigInteger` -> `Integer`. `ForeignKey("linkedin_jobs.ID", ondelete="CASCADE")` retained.
- **Untouched on purpose:** `Job.job_id` (BIGINT live, matches), `ApplicationLog.id`, `StagingJob.id`, and the `BigInteger` import (still used by those).

## 3. Verbatim verification output

```
tables: 60
nb4_dr0pd34db0x001 (head)
   66 /home/main-server/before_B.txt
   63 /home/main-server/after_B.txt
57,59d56
< INFO  [alembic.autogenerate.compare] Detected type change from ENUM('Applied', 'Phone Screen', 'Interviewing', 'Technical Assessment', 'Rejected', 'Offer', 'Closed') to Enum('Applied', 'Phone Screen', 'Interviewing', 'Technical Assessment', 'Rejected', 'Closed', 'Offer', name='applicationstatus') on 'application_logs.status'
< INFO  [alembic.autogenerate.compare] Detected type change from INTEGER(display_width=11) to BigInteger() on 'application_logs.job_id'
< INFO  [alembic.autogenerate.compare] Detected type change from INTEGER(display_width=11) to BigInteger() on 'linkedin_jobs.ID'
```

Post-restart smoke check: `/jobs 200` (container `Up 35 seconds`, port 8000). The first `curl` after the restart returned `000`, which was the startup window and resolved itself.

## 4. Acceptance criteria

| Criterion | Result | Note |
|---|---|---|
| No code depends on `ApplicationStatus` iteration order | PASS | Hits are name lookups (`ats.py:37` `ApplicationStatus[status_raw]`; `jobs.py:65` `[ApplicationStatus[s] for s in statuses]`, which loops over request strings, not the enum), a hard-coded ordered list in `dashboard.py:89-95`, and column/schema typing. `templates/` and `airflow/` returned exit code 1 (no hits). The front end keeps its own lists (`ALL_STATUSES` in `jobs.html:244`, `jobs_enhancements.js:187` with `OFFER:5, CLOSED:6`), and both already had Offer before Closed. |
| Before/after diff removes exactly three lines, adds none | PASS | Section 3. |
| No `add_table`/`remove_table`, one head, 60 tables | PASS | |
| No migration created or edited; only `domains/jobs/models.py` changed | PASS | `git diff --stat` showed one file. |
| Jobs page loads on the new model after restart | PASS | `/jobs` 200. |
| ATS page loads and a status log succeeds | **WARN: NOT VERIFIED** | The browser click sent no request (section 5). The `application_logs` INSERT with the new `Integer` and enum order has not been exercised through the app. |

**Substitution:** the work order's second iteration-pattern grep was interrupted by the operator (Ctrl-C) and never ran. It was replaced by reading every `ApplicationStatus` hit from the first grep (`domains/`, `routers/`) plus a scoped re-run over `templates/` and `airflow/` (`*.py`, `*.html`, `*.js`).

## 5. Pre-existing issue found during verification (not caused by WO#48)

**Symptom:** On `/jobs`, clicking a status button (tested with **Closed**) shows the toast "Marked as Closed", but the card does not update and **no request reaches the server**. `docker logs -f` showed only page-load requests (`GET /jobs`, `/jobs/stage`, `/jobs/rows`) and no `POST /ats/log`.

**Why it is not a WO#48 regression**
- A baseline test was run: WO#48 was reverted (`b2688c4`), the container restarted, and the click retried. The operator reported the same behavior. The logs shown for that run contained only page-load lines, no `POST /ats/log`. The change was then re-applied (`0161d05`).
- The change touches only Python model declarations, and the server never received the request.

**What the code shows**
- Every status button, including Closed, follows the same pattern: `hx-post="/ats/log"` + `hx-vals='{"job_id":..., "status":"CLOSED"}'` + inline `onclick="showToast('...')"`. See `_job_row_desktop.html:35-41`, `_job_row_mobile.html:52-78`, `ats_buttons.html`.
- The toast comes from the inline `onclick`, which runs in the browser regardless of HTMX. The POST comes only from HTMX. A toast with no request therefore means HTMX is not processing the click.
- `templates/base.html:33` loads HTMX from a CDN: `<script src="https://unpkg.com/htmx.org@1.9.10"></script>`.

**Root cause: unconfirmed.** The `typeof htmx` Console check and Console errors were not reported. Leading hypothesis: HTMX is not loading (unpkg blocked/unreachable from the browser, an ad blocker, or an earlier JS error). Also observed: `GET /static/js/mobile.js` returns **404** on every page load. `static/js/` contains only `base.js`, so some template references a file that does not exist. Whether this is related is unknown.

**Suggested tickets (separate work orders, not bundled into WO#48 per GOVERNANCE 4.5)**
1. **Status buttons send no request on `/jobs`.** Diagnose with `typeof htmx` in the Console and the Network tab. Likely fix: vendor HTMX under `static/js/` instead of unpkg, removing an external runtime dependency.
2. **`/static/js/mobile.js` 404.** Remove the reference or add the file.
3. **Toast fires regardless of outcome.** It is on the button's `onclick`, so it shows even if the request fails or never happens. Move it to `hx-on::after-request` / `htmx:afterRequest` and show it only on success.

## 6. Git state and history noise

- Branch `wo48-jobs-models-align` at `cc9b514`, fast-forward merged into `main`. The branch is **not** deleted.
- During the baseline test, `main` received two extra commits: `b2688c4` (revert) and `0161d05` (reapply). Net content change on `main` equals WO#48. Reverts/reapplies were chosen over rewriting history.
- `main` is several commits ahead of `origin/main` (one before this WO, plus `cc9b514`, `b2688c4`, `0161d05`). **Nothing has been pushed.**
- **Unconfirmed:** the final command (`git revert --no-edit HEAD && docker compose restart web...`) printed `Restarting` and the paste ended there. The command also appeared to have stray characters (`webeb`), probably a paste glitch, since the output named `life_os_web`. Whether the container finished restarting on the reapplied code is not confirmed.

## 7. Open items for the main agent

1. **Confirm final state.** Run `git log --oneline -4` (expect `0161d05` on top), `git diff cc9b514 HEAD -- domains/jobs/models.py` (expect empty), then `docker ps | grep life_os_web` and `curl /jobs` (expect 200).
2. **Verify the write path without the front end** to close the last acceptance row. POST to `/ats/log` with `job_id` and `status` form fields using a **test job**, then confirm the `application_logs` row (`SELECT ... ORDER BY id DESC LIMIT 1`) and delete it. Try `OFFER` and `CLOSED`, the two members whose position moved. Alternatively fix ticket 1 first and use the UI.
3. **File the three tickets in section 5.**
4. **Do not treat WO#48 as fully closed** until item 2 is done. Risk is small (MariaDB ENUM and column handling at runtime is unaffected by member order or Integer vs BigInteger), but the criterion is unverified.

## 8. Notes and out-of-scope observations (not acted on)

- **Remaining noise:** 63 `Detected` lines remain, owned by WO#49 (noise) and WO#50 (real schema gaps), as planned.
- **Migration docstring mismatches:** `b80965cfe3ac_dynamic_categories.py` has a docstring saying `Revision ID: b80965cfe3ab` while its code uses `...ac`. `j0b_sc0ut_h34lth001`'s docstring says `Revises: j0b_sc0ut_upgr4de001` but its code uses `241327ca1bae`. Alembic reads the code, so these are harmless but misleading.
- **`StagingJob.status`** uses `Enum(StagingJobStatus)` without `values_callable`, unlike the rest of the codebase. Works only because names equal values.
- **Possible WO#50 candidates:** `ix_linkedin_jobs_fit_score_id` and `ix_linkedin_jobs_search_date` are declared in `Job.__table_args__`. If missing live, they belong in WO#50.
- **Runtime effect:** SQLAlchemy does not use ENUM member order at runtime, so the reorder only silences autogenerate. Pydantic/OpenAPI enum listings in `/docs` now show the new order (matters only for schema snapshot tests).

## 9. Process lessons for future work orders

1. **Placeholder paths bite.** The first command block used `~/path/to/internal_dataplayground`, which does not exist. Give real paths or derive them (`git rev-parse --show-toplevel`).
2. **Multi-line pastes that include `exit` are dangerous.** Pasting `docker exec -it ... bash` followed by more commands runs the remainder on the host, and a stray `exit` ended the operator's SSH session. Use `docker exec life_os_web <cmd>` one command at a time.
3. **Set `GIT_PAGER=cat` up front.** `git diff` opened a pager that looked like a hang.
4. **Scratch files in container `/tmp` do not survive a restart.** Write baselines to the host (`~/before_B.txt`).
5. **Never `git add .` here.** The repo has untracked clutter (`db_backups/`, `pcsx2/`, `__pycache__`).
6. **Build a baseline-regression check into acceptance criteria** when a smoke test depends on UI behavior. A pre-existing front-end bug cost several rounds before it could be separated from the change.
7. **Verify the container sees host edits** (`docker exec ... grep`) before running checks. Here `domains/` is bind-mounted, so no rebuild was needed, but that was not known in advance.

# Work Order #51 — Jobs Front-End Fixes: HTMX Not Firing, `mobile.js` 404, Premature Toast

*Three front-end tickets raised by the WO#48 postmortem (§5). On `/jobs`, clicking a
status button (tested with **Closed**) shows the toast "Marked as Closed" but no
`POST /ats/log` reaches the server and the card never updates. This was reproduced on
the pre-WO#48 baseline (`b2688c4`), so it pre-dates every model change. It also blocks
the last unverified WO#48 criterion (a status log through the app).*

*Root cause is **unconfirmed**. Leading hypothesis: HTMX is not loading, because
`templates/base.html:33` pulls it from `https://unpkg.com/htmx.org@1.9.10` at runtime.
Step 1 must prove or disprove this before anything is edited.*

---

## ROLE
You are a front-end debugging engineer, not a feature builder. You diagnose first, fix
only what the evidence supports, and change nothing on the server side. You do not
redesign the buttons, the page, or the toast system.

## HARD BOUNDARIES
- Edit only: `templates/base.html` (the HTMX `<script>` line), the job-row/ATS button
  templates (`_job_row_desktop.html`, `_job_row_mobile.html`, `ats_buttons.html`), the
  template that references `mobile.js`, and create `static/js/htmx.min.js`.
- No Python, no models, no migrations, no router or endpoint changes, no DAG changes.
  `/ats/log` behavior must not change.
- **Do not upgrade HTMX.** Vendor exactly `1.9.10`. A version change is a behavior
  change and a separate ticket.
- Do not touch `ALL_STATUSES` (`jobs.html`), `jobs_enhancements.js` status lists, or the
  status button labels, colors, or ordering.
- Do not vendor or alter any other CDN script (marked.js, fonts, etc.). List them under
  Notes only.
- **Step 1 is a gate.** If `htmx` turns out to be defined and working in the browser,
  STOP after Step 1 and report: the hypothesis is wrong and Steps 3–6 do not apply.
- If instructions conflict with actual code found, STOP and report.

## HANDLING PRE-EXISTING BUGS DISCOVERED DURING VERIFICATION
1. Do NOT fix — out of scope by default.
2. Reproduce against the pre-change baseline to confirm it is not a regression.
3. Report under Notes with enough detail to file a ticket.
4. Mark the related criterion ⚠️, not ❌, with a one-line explanation.

## WORKING METHOD
Execute in order; verify after each behavior-relevant step. Browser checks are done by
the operator, who pastes DevTools output or screenshots. State any substitution
explicitly and mark ⚠️. Quote command output verbatim.

## OPERATOR RULES (lessons from WO#48–50 — apply to every command)
1. **Real values only.** Never paste a command containing `<...>` placeholders. Fill
   every value first. Derive the repo root with `git rev-parse --show-toplevel`.
2. **One command per paste.** Never paste `docker exec -it ... bash` followed by more
   lines (the rest runs on the host), and never include `exit`. Use
   `docker exec life_os_web <cmd>` instead.
3. **`export GIT_PAGER=cat`** before any git command.
4. **Baselines live on the host** (`~/`), not container `/tmp`.
5. **Stage by explicit path.** Never `git add .` (untracked `db_backups/`, `pcsx2/`,
   `__pycache__` live in this repo).
6. **Work on a branch** (`wo51-jobs-frontend-fixes`); merge only after verification.
7. **Verify the container sees host edits** (`docker exec life_os_web grep ...`) before
   checking results.
8. **Baseline-regression rule.** Test UI behavior on the pre-change commit first. This
   WO's baseline is already known (buttons dead on `b2688c4`); re-confirm it in Step 1.
9. **Destructive SQL.** Every status click writes an `application_logs` row. Take a dump
   first. Never delete rows you did not create in this session. Before any DELETE,
   `SELECT` the exact rows including `created_at`, confirm they fall inside the test
   window and the count equals the number of clicks you made, then delete by those
   exact ids.
10. **Record the commit hash** with `git log --oneline -1` immediately after committing.
11. **Confirm a restart or hard-reload before trusting a result.** Browsers cache
    scripts: use a hard reload (Ctrl+Shift+R) or a private window, and confirm in the
    Network tab which file was actually served.

## OUTPUT FORMAT
1. Files created  2. Files moved  3. Files edited (path — description)
4. Acceptance criteria results (✅/❌/⚠️)  5. Verbatim command/DevTools output  6. Notes

## ROLLBACK
`git revert <commit>` (restores the unpkg `<script>` line and the old button markup)
and `rm static/js/htmx.min.js` if it remains.

---

## SCOPE
Edit: `templates/base.html`, the three button templates named above, and whichever
template references `mobile.js` (found in Step 4).
Create: `static/js/htmx.min.js`.
Read-only: everything else, including `domains/jobs/routers/ats.py` and `jobs.py`.
Locate the templates with
`git ls-files | grep -E "_job_row_desktop|_job_row_mobile|ats_buttons|base\.html"`.

## STEPS
0. **Setup (host).** `cd "$(git rev-parse --show-toplevel)/internal_dataplayground"`;
   `export GIT_PAGER=cat`; `git status --short` (expect only untracked clutter);
   `git switch -c wo51-jobs-frontend-fixes`; record `git log --oneline -1`.

1. **Diagnose (read-only, browser).** Open `/jobs` in a **private window with extensions
   disabled**, DevTools open, hard reload. Report all of:
   a. Console: `typeof htmx` → `"object"` or `"undefined"`.
   b. Network tab, filter "htmx": the status of the `unpkg.com` request (200, blocked,
      failed, or absent) and any Console errors on load.
   c. Repeat (a) in your normal browser profile. If it differs, an extension is the cause.
   d. Does HTMX work on a *different* page? (e.g. a habit check-in, a recipe action).
      If other pages work, the unpkg hypothesis is weakened: report that.
   e. From the server host: `curl -sI https://unpkg.com/htmx.org@1.9.10 | head -5`.
   f. Click **Closed** on a job. Is a `POST /ats/log` visible in the Network tab? Do
      the server logs (`docker logs life_os_web --tail 20`) show it?
   **Decision gate:** `htmx` undefined → continue to Step 3. `htmx` defined and working
   → STOP and report (see HARD BOUNDARIES).

2. **Impact audit (read-only).** `grep -rlE "hx-(get|post|put|patch|delete|trigger)" templates domains --include=*.html`
   and list every page that depends on HTMX. Step 3 changes the script on all of them.

3. **Vendor HTMX 1.9.10.** On the host:
   `curl -fsSL -o static/js/htmx.min.js https://unpkg.com/htmx.org@1.9.10/dist/htmx.min.js`.
   Record `ls -l static/js/htmx.min.js` and `sha256sum static/js/htmx.min.js`; the file
   must start with an htmx 1.9.10 banner (`head -c 200`). Replace the unpkg tag in
   `base.html` with `<script src="/static/js/htmx.min.js"></script>`, keeping its
   position and any `defer`/ordering the original had. Check the license shipped with
   the release and record it.

4. **`mobile.js` 404.** `grep -rn "mobile.js" templates domains static --include=*.html --include=*.js`
   to find the reference. Run `git log --all --oneline -- '*mobile.js'` to see whether
   the file ever existed. **Owner decision:** if it never existed or was deliberately
   removed, delete the `<script>` reference; if it existed and held behavior something
   still needs, STOP and report instead. Never create a placeholder `mobile.js`.

5. **Toast only on success.** In each of the three button templates, for every status
   button: remove the inline `onclick="showToast('...')"` and add
   `hx-on::after-request="if(event.detail.successful) showToast('<same text as before>')"`.
   Keep the toast text identical. Confirm `hx-on::` is supported in 1.9.10; if not, use
   an `htmx:afterRequest` listener in the same template instead. Do not change
   `hx-post`, `hx-vals`, `hx-target` or `hx-swap`.

6. **Verify in the browser** (private window, hard reload, test job only; record its id
   and the time of each click):
   a. Network tab shows `htmx.min.js` served from `/static/js/` with status 200.
   b. Clicking **Offer**, then **Closed** sends `POST /ats/log` (server logs show it,
      status 200) and the card updates.
   c. The toast appears **after** the response, not before.
   d. Failure path: DevTools → Network → "Offline", click a status button. No toast
      appears and no row is written.
   e. Mobile layout (DevTools device mode): the same status buttons work.
   f. Console is free of new errors; `/static/js/mobile.js` no longer appears as 404.

7. **DB confirmation (closes WO#48's last criterion).**
   `docker compose exec db mariadb -u data_playground -p jobs -e "SELECT id, job_id, status, created_at FROM application_logs ORDER BY id DESC LIMIT 5;"`
   Expect exactly the rows from your clicks, `status` stored as `Offer` and `Closed`,
   with `created_at` inside your test window. Per Rule 9, delete only those rows, by id,
   after you have seen them.

8. **Smoke the other HTMX pages** found in Step 2 (one action per domain). Report any
   that behave differently from before.

## ACCEPTANCE CRITERIA
- [ ] Step 1 evidence reported (including whether HTMX works on other pages) and the
      decision gate result stated.
- [ ] `static/js/htmx.min.js` created, version banner confirmed 1.9.10, size and SHA-256
      recorded, license noted; `base.html` no longer references `unpkg.com` for HTMX.
- [ ] Clicking a status button sends `POST /ats/log` and the card updates.
- [ ] Toast appears only after a successful response (offline test shows none).
- [ ] `application_logs` rows for `Offer` and `Closed` confirmed in the DB with correct
      values (this closes WO#48's open criterion), and only the test rows removed.
- [ ] `/static/js/mobile.js` 404 gone, or the owner's decision recorded.
- [ ] All pages found in Step 2 still work.
- [ ] Only the files in SCOPE changed (`git diff --stat`); no Python or migration edits.
- [ ] Commit hash recorded.

## For the next work order (not part of this one)
Audit and vendor any remaining runtime CDN dependencies in `base.html` (the audit list
from Step 3 notes). Ticket C steps 2–4 (declare undeclared indexes, remove the WO#49
guard) are independent of this WO.

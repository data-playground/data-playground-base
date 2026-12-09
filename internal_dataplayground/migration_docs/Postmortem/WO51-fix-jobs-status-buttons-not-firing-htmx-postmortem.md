# WO#51 Postmortem: Jobs status buttons dead after fetchJobs

*Work Order #51, Jobs front-end fixes. Merged to local `main` as `d0a0043` (fast-forward from `4171301`).*

## 1. Summary

On `/jobs`, clicking a status button (tested with **Closed**) showed the toast 'Marked as Closed' but sent no `POST /ats/log`, and the card never updated. The symptom was first reproduced on the pre-WO#48 baseline (`b2688c4`), so it was not caused by any model change.

WO#51 as written assumed the cause was HTMX failing to load from `https://unpkg.com/htmx.org@1.9.10`. **That hypothesis was wrong.** The investigation showed HTMX loads fine. The real cause is that `fetchJobs()` in `jobs.html` inserts rows with `appendChild(template.content.cloneNode(true))`. HTMX 1.9 does not observe DOM mutations, so those rows keep their `hx-*` attributes but never get HTMX handlers. The inline `onclick="showToast(...)"` still fires, which produced the toast with no request.

The fix was seven added lines in `jobs.html` (`htmx.process()` on the two row containers after insertion) and removal of a dead `<script src="/static/js/mobile.js">` tag in `base.html`. The WO's original scope (vendoring HTMX, rewriting the toast in three button templates) was dropped.

**Verification status: partial.** The diff, the served page and one new `application_logs` row support the fix, but the browser checks for the revised acceptance criteria were not reported back. See section 6.

## 2. Impact

- Every row added by `fetchJobs()` (any filter change, quick-filter pill, or Load More) had dead status buttons. Because the default filters currently match nothing on first load, that is effectively every row a user ever sees on `/jobs`.
- The keyboard status shortcut (`triggerAtsOnFocusedRow` in `jobs_enhancements.js`) calls `.click()` on those same buttons, so it was dead too.
- Job title links and mobile card titles use `hx-get` for the detail panel. They sit in the same inserted rows, so they are very likely affected as well (not directly tested; the keyboard path opens the panel through `htmx.ajax`, which does not depend on processing).
- It blocked the last unverified WO#48 criterion (logging a status through the app).

## 3. Timeline of the investigation

| Step | Evidence | Conclusion at the time |
| --- | --- | --- |
| WO drafted | Toast shows, no POST, reproduced on `b2688c4` | Hypothesis: unpkg load failing |
| Review of WO text | Banner check, host `curl`, `hx-on` swap timing, `<...>` placeholders all had problems | Corrections issued; gate in Step 1 kept |
| Phase A (host, read-only) | `mobile.js` referenced only at `base.html:89`; no git history for it; `static/js/` holds only `base.js`. unpkg returns a normal 301 from the server | `mobile.js` is a dead reference |
| Code read | `jobs.html:368-369` uses `cloneNode`; no `htmx.process` anywhere in jobs code | Second hypothesis: missing `htmx.process()` |
| Browser: `typeof htmx` | `"object"`; screenshot shows `htmx.min.js` 200 from disk cache | Hypothesis 1 disproven (gate triggered) |
| Browser: click Closed on a row | No POST | (Misread, see section 5) |
| Browser: `!!btn['htmx-internal-data']` | `false` on a button that existed | HTMX never initialized that button |
| Browser: fresh load | `querySelector('.ats-btn')` was `null`; `curl /jobs` found 0 `hx-post="/ats/log"` | First page renders no rows; all buttons come from `fetchJobs()` |
| `curl /jobs/rows` with loosened filters | 4200 `hx-post="/ats/log"` matches | Endpoint returns rows; buttons are valid markup |
| Browser: `htmx.process(tbody)` | Flag flipped to `true` | Hypothesis 2 confirmed |

## 4. Root cause

`jobs.html` (inside `fetchJobs`) did:

```js
if (desktopTpl && tbody) tbody.appendChild(desktopTpl.content.cloneNode(true));
if (mobileTpl && mobileList) mobileList.appendChild(mobileTpl.content.cloneNode(true));
```

HTMX 1.9 scans the document once at load. It has no MutationObserver, so nodes added later are inert unless something calls `htmx.process(node)` (swaps via HTMX do this automatically; hand-rolled DOM insertion does not). The rows are served inside `<template>` elements by `/jobs/rows` (`partials/jobs_rows.html`), which makes the problem more likely to be missed: the markup looks correct in DevTools, and the inline `onclick` toast works without HTMX.

The row-server-side rendering rework (commit `212cb24`, 'Optimizing rows getting queried') moved row loading from full-page render to client-side insertion. That is the likely introduction point, though git history was not bisected.

**Unexplained, labeled as a hypothesis:** `application_logs` already held `Offer` rows (ids 41 and 42, job 3907) from Dec 6-7. Server-rendered rows on the initial page *are* processed by HTMX at load, so status clicks on those would have worked whenever the first page happened to contain rows. If that is what happened, the bug only shows when the first page is empty or after any `fetchJobs()` call. Those rows could also have come from another path (for example, direct SQL during WO#48 testing). This was not checked.

## 5. What went wrong in the investigation

1. **The wrong hypothesis was baked into the WO title and scope.** The toast-without-POST symptom fits 'HTMX not loaded', so the WO committed to vendoring HTMX before any browser evidence existed. The Step 1 decision gate ('if `htmx` is defined, STOP') is what prevented a pointless change from shipping. Keep that pattern.
2. **A misread result.** When the click test on initial rows showed no POST, it was treated as ruling out the missing-`htmx.process()` theory. In fact there were no initial rows to click: `/jobs` renders zero buttons on first load, and every row the tester clicked came through `fetchJobs()`. The theory was only restored after a console check returned `null`, then `curl /jobs` returned 0 matches. About two rounds were lost.
3. **Console checks run without confirming the element existed.** Several sequences threw `Cannot read properties of null`. A check that dereferences `document.querySelector(...)` should first confirm the element is present, or the result is noise.
4. **Draft WO text had defects** found only on review: a wrong version check (htmx 1.9.10 has no leading banner), a host-side `curl` offered as proof about the browser's network, a per-button `hx-on::after-request` that cannot work because the swap target is the parent `.ats-buttons` (the clicked button is removed before `afterRequest` fires), and `<...>` placeholders that contradicted Operator Rule 1.
5. **The signal in the server logs was ambiguous.** A `POST /ats/log 200` appeared among unrelated soccer requests. It was correctly treated as non-evidence, but it shows why 'is there a POST in the logs' needs a timestamp tied to a specific click.

## 6. Acceptance criteria

Results against the revised WO#51 criteria.

| Criterion | Result | Note |
| --- | --- | --- |
| Fresh `.ats-btn` has `htmx-internal-data` true without manual processing | ⚠️ | Not reported after the fix. Before the fix it was `false`; manual `htmx.process` made it `true` |
| Click on a first-load row and a Load More row sends `POST /ats/log` (200) and updates the card | ⚠️ | No browser/Network result reported. Row 43 in the DB suggests at least one click worked |
| `Offer` and `Closed` rows confirmed in DB; only test rows removed | ⚠️ | Only `Closed` observed this session (id 43, job 1651, `2026-12-09 02:06:28`, `created_at` is UTC via `utcnow`). No `Offer` row seen. No rows deleted |
| `mobile.js` 404 gone, or decision recorded | ⚠️ | Reference removed from `base.html`; 404 absence not re-checked in the browser. The pre-fix 404 was observed (`jobs:691`) |
| Only files in SCOPE changed | ✅ | `git diff --stat`: `jobs.html` (+7), `base.html` (-3) |
| Commit hash recorded | ✅ | `d0a0043` |
| Served page contains the fix | ✅ | `curl /jobs \| grep -c 'htmx.process'` returned 2; no restart needed |

Original-WO criteria that no longer apply: vendoring `htmx.min.js` (version, SHA-256, license) and `base.html` no longer referencing unpkg. Both were dropped because HTMX loads correctly.

## 7. Files changed

**Edited**

- `domains/jobs/templates/jobs.html`: after the two `cloneNode` insertions, added a guarded `htmx.process(tbody)` and `htmx.process(mobileList)`. HTMX skips already-initialized nodes, so re-processing the container on Load More is expected to be safe (not directly tested).
- `templates/base.html`: removed the `<script src="/static/js/mobile.js">` tag and its comment. The file never existed in git history (`git log --all -- '*mobile.js'` empty) and is absent from `static/js/`.

**Not changed:** Python, models, migrations, DAGs, the three button templates, `ALL_STATUSES`, toast text, HTMX version or source.

## 8. Pre-existing issues found (not fixed here)

Per §4.5, these are separate tickets.

1. **Toast fires before the request and on failure.** The inline `onclick` runs on click regardless of outcome. A correct fix is a single delegated listener (for example on `document.body` for `htmx:afterRequest`, checking `event.detail.successful` and the request path), because the clicked button is swapped out with its parent and per-button `hx-on` will not run. Note `jobs_enhancements.js` also toasts on its keyboard path.
2. **Empty first page.** `/jobs` renders zero rows with the defaults (`quick=high` means score >= 90, 'Hide applied' on, plus a date window). Confirm this is intended; it hides the problem in section 4 on first load.
3. **Runtime CDN dependencies.** HTMX, CodeMirror and fonts load from third parties in `base.html`. Vendoring HTMX 1.9.10 is optional hardening (a server or client without internet would break every HTMX page), not a fix for this bug.
4. **Other pages that insert HTML by hand.** Any code that uses `innerHTML`/`cloneNode` with `hx-*` markup outside an HTMX swap has the same bug class. `jobs.html` also sets `feedback.innerHTML` and `list.innerHTML` (the latter inline `onchange`, not `hx-*`, so likely fine). A repo grep for `innerHTML|insertAdjacentHTML|cloneNode` against files containing `hx-` attributes would size this; it was not done.

## 9. What went well

- The decision gate stopped a no-op change (vendoring) before any file was edited.
- Investigation stayed read-only until the cause was proven by a single console experiment (`htmx.process` flipped the flag).
- Operator rules held: branch before edits, explicit-path staging, `git diff` reviewed before commit, fast-forward merge only, no destructive SQL.
- The fix is minimal and independently revertable, and unrelated findings were ticketed rather than bundled.

## 10. Rollback

`git revert d0a0043`. At merge time `origin/main` was still `4171301`, so the change was local only until pushed.

## 11. Open items

1. Run the browser checks that were skipped: flag is `true` on fresh rows without manual processing; Offer and Closed each send a 200 POST and update the card; a Load More row works; the keyboard shortcut works; the `mobile.js` 404 is gone.
2. Decide on row 43 (job 1651, Closed): keep it, or delete by id after dumping `application_logs`. Leave ids 41 and 42 (job 3907, Offer) alone; they predate this work.
3. Push `main` to origin.
4. File the tickets in section 8.

## 12. Candidate governance amendments

- **Reproduce before choosing a fix.** A work order that names a root cause in its title should either include a Step 1 gate with a clear 'wrong hypothesis' exit (as WO#51 did) or phrase the cause as a suspicion.
- **HTMX rule for hand-inserted DOM.** Any code that inserts `hx-*` markup outside an HTMX swap must call `htmx.process()` on the inserted container. Worth a line in §3 or the front-end section, since HTMX 1.9 cannot detect this itself.
- **Evidence rules for browser checks.** Console probes should confirm the target element exists before reading properties. 'No POST' claims should be tied to a specific click, using the Network tab with Preserve log, not shared server logs.
- **Close the loop on verification.** Mark a criterion ⚠️ until the observation is reported, and do not merge on a diff and a DB row alone when the criterion is a browser behavior.

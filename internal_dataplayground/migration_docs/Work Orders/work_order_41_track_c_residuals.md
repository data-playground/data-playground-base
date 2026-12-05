# Work Order #41 — Track C Residuals (Line-Limit Exceptions & Authorization Trail)

*Track C left three files over the 300-line ceiling because the original work orders'
STEPS and ACCEPTANCE CRITERIA conflicted: `ci_files.py` (324, WO#24 Part B),
`media_recommend.py` (316) and `media.py` (309) (WO#28). It also left one authorization
gap: WO#26 reversed an explicit "do not fix" instruction without a verbatim quote on
record. Each part below is gated on an owner decision — this work order asks first.*

---

## ROLE
You are a refactoring engineer closing out decisions the previous router splits could
not make themselves. Parts A–C are owner-gated: you may not move a function until the
owner has chosen. Part D is read-only.

## HARD BOUNDARIES
- **Step 1 is a decision request. Do not start any part until the owner has answered for
  that part.** "Accept as documented exception" is a valid answer and means no code change.
- No endpoint's URL path, HTTP method, request/response shape, or template name changes.
- Preserve each file's `main.py` registration; every new router file gets registered,
  and registration order must keep literal paths ahead of parametric `/{id}` routes.
- `_USE_GEMINI` import-time read and the `asyncio.to_thread` wrapping in
  `domains/media/routers/_recommend_pipeline.py` are untouched.
- Only touch files named in the chosen part's SCOPE, plus `main.py`.

## HANDLING PRE-EXISTING BUGS DISCOVERED DURING VERIFICATION
1. Do NOT fix — out of scope by default.
2. Reproduce against the pre-change baseline to confirm it is not a regression.
3. Report under Notes with enough detail to file a ticket.
4. Mark the related criterion ⚠️, not ❌, with a one-line explanation.

## WORKING METHOD
Run `scripts/check_router_line_limits.py` first (the real script — earlier postmortems
only had `wc -l`). Then ask for decisions. Then execute only approved parts, one commit
per part.

## OUTPUT FORMAT
1. Files created  2. Files moved  3. Files edited (path — description)
4. Acceptance criteria results by part  5. Notes

## ROLLBACK
`git checkout` on touched files; `git rm` new router files; revert the `main.py` lines.

---

## SCOPE
`domains/code_intel/routers/ci_files.py`, `domains/media/routers/media_recommend.py`,
`domains/media/routers/media.py`, new router files named below, `main.py`,
`scripts/check_router_line_limits.py` (run only).

## STEPS
1. **Real line counts.** Run the lint script across the repo. Report every router over
   300 lines — not only the three expected. Reconcile with `wc -l` figures in WO#24/#28.
2. **Request decisions** (present this list and wait):
   - **A. `ci_files.py` (324):** Option A — accept as a documented exception (record the
     reason in the exceptions list WO#40 uses and in GOVERNANCE §1.2 via WO#46); or
     Option B — move `update_comment_status` (~30 lines, no docstring) to a new small
     file (`ci_comment_status.py`) or into `ci_batch.py`. Recommendation: B.
   - **B. `media_recommend.py` (316):** move `recommendation_history` (`GET
     /media/recommend/history`) to a new `media_recommend_history.py`; or accept.
   - **C. `media.py` (309):** move `update_notes` to a new `media_notes.py`; or accept.
   - **D. Recipes `__import__` fix (WO#26):** supply a verbatim authorization quote for
     overriding the work order's "do not fix", **or** approve splitting that change into
     its own commit. State which.
3. **Execute approved parts.** For each move: copy verbatim, keep the same `/prefix`,
   drop only imports that become unused *because of the move*, register in `main.py` in
   an order that preserves specific-before-catch-all. List every route of both files and
   confirm zero `(method, path)` collisions and zero shadowing.
4. **Recipes commit hygiene (if D chose a split).** Inspect git history. If the
   `__import__` change is bundled with the router split, separate it into its own
   commit without altering code content.
5. **Re-run the lint script** and report all counts again.

## ACCEPTANCE CRITERIA
- [ ] Step 1 output is the real lint script's, quoted verbatim.
- [ ] Decisions A–D recorded with the owner's words; no part executed without one.
- [ ] Each executed move: both files ≤ 300 lines; routes unchanged; registered; no shadowing.
- [ ] Each declined move: listed as an accepted exception with the reason, for WO#40/#46.
- [ ] Authorization trail for the recipes fix recorded (quote) or commit separated.
- [ ] Dead imports found along the way are **not** fixed here; they go to WO#42.

## For the next work order (not part of this one)
WO#42 removes dead imports in the same media/recipes files, so it must run after this one.

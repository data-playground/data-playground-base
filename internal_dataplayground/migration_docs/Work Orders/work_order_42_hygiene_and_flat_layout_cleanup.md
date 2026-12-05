# Work Order #42 — Dead-Code Hygiene & Flat-Layout Cleanup

*A bundle of small, zero-behavior-change cleanups that earlier postmortems each
deferred "to a standalone ticket" per GOVERNANCE §4.5, plus the old-flat-layout audit
open since WO#10. Tasks are independent and must stay in **separate commits**.*

---

## ROLE
You are a refactoring engineer doing mechanical cleanup. Every task removes something
proven unused or fixes a stale comment. You do not change behavior.

## HARD BOUNDARIES
- One commit per task. Never mix tasks.
- Every deletion needs proof first (grep across the whole repo, including `airflow/`,
  `tests/`, templates, and docs). If proof is ambiguous, leave it and report.
- No endpoint, schema, template-output, or route change.
- Files WO#41 touches (`media_recommend.py`, `media.py`, `ci_files.py`) — run **after**
  WO#41 has landed or been declined.
- `blog_agents.py` and `services/ai/` are out of scope (WO#44). `domains/medium/`
  docstrings are WO#47.
- Owner-decision items below default to "leave", not "delete".

## HANDLING PRE-EXISTING BUGS DISCOVERED DURING VERIFICATION
1. Do NOT fix — out of scope by default.
2. Reproduce against the pre-change baseline to confirm it is not a regression.
3. Report under Notes with enough detail to file a ticket.
4. Mark the related criterion ⚠️, not ❌, with a one-line explanation.

## WORKING METHOD
For each task: prove, edit, run `pyflakes` on touched files and `python -m py_compile`,
re-render/import as applicable, commit.

## OUTPUT FORMAT
1. Files created  2. Files moved/deleted  3. Files edited (path — description, one line
per task)  4. Acceptance criteria by task  5. Notes

## ROLLBACK
Revert the individual task's commit.

---

## SCOPE
Per task below. Read the whole repo for proof greps.

## TASKS

**T1 — Media dead imports (WO#28 §9.1).** `media_recommend.py`: remove `import json`
(top-level; `_gemini_explain` does its own local import), `and_`, `UserMediaStatus`.
`media.py`: change `select, desc, func` to `select, func`; remove
`RecommendationMediaType`. Prove each unused.

**T2 — Planning leftovers (WO#30 §9.4, §9.7).** `weekly_plan.py`: remove unused `json`,
`Optional`, `Form`. `weekly_plan_confirm.py`: remove unused `day_names` local. Update
the header docstrings of `weekly_plan_generator.py` and `weekly_plan_shopping.py` so all
four planning router files describe the same four-file layout.

**T3 — Journal leftovers (WO#25 §4).** Remove unused `and_` import. `_get_calendar_dates()`
has a type hint (`set[...]`) that contradicts its dict-returning body and appears to have
no caller: prove callers, then either delete it (no callers) or correct the hint —
report which.

**T4 — Habits.** Apply the pending `HabitLog` docstring edit from WO#23 §4.5/§7.4 (remove
only the obsolete "NOTE" paragraph; keep the rest; `UniqueConstraint` untouched). Owner
decision: the unused `log = logging.getLogger(...)` and `import logging` in habits routers
— **leave unless the owner says delete**. Rewrite the `core/base_model.py` docstring
sentence claiming root `models.py` still re-exports `Base` (it was deleted in WO#22); keep
the warning that importing a different `Base` splits the registry.

**T5 — Stale shim comments (WO#26 §8.3).** `domains/recipes/models.py` docstring still
describes a root-`models.py` re-export shim that no longer exists; same check for every
`domains/*/models.py` header ("re-exported from root models.py…"). Reword to history only.

**T6 — Dead template files.** Grep the whole repo (including `base.html` and every other
domain's templates) for `recipe_micro_partials.html` (WO#7/#26) and `account_options.html`
(WO#5). If zero references: delete. Otherwise leave and report who references it.

**T7 — Flat-layout leftovers (WO#10 §4.7, finance postmortem §5.3).** Audit and list
anything remaining at the old flat locations: `routers/` should hold only `dashboard.py`
and `_helpers.py` (plus `__init__.py`); `templates/` only `base.html`, `dashboard.html`,
`404.html`, `500.html` and genuinely shared partials; `static/` only global assets. For any
domain-specific leftover whose replacement under `domains/` is confirmed working, delete it.
Resolve `templates/desktop.ini` (investigate why it is tracked; delete if nothing needs
it). **Decision:** `routers/_helpers.py` (`html_error()`) stays in place, or moves to
`core/http_helpers.py` — default is leave and document it as intentionally shared.

**T8 — Finding ticket text.** Write ticket text for the WO#30 registration bug
(`weekly_plan_generator`/`weekly_plan_shopping` were never registered, so
`POST /plan/generate` and `GET /plan/{id}/shopping` returned 404) so it exists as its own
record, per WO#30 §8a. No code.

## ACCEPTANCE CRITERIA
- [ ] Each task is its own commit with the proof grep quoted in the report.
- [ ] `pyflakes` on every touched file shows no new warnings and strictly fewer old ones.
- [ ] Zero behavior change: route tables identical before/after (diff the OpenAPI paths).
- [ ] Owner-decision items left alone unless an answer is on record.
- [ ] T7 lists every leftover found, deleted or retained, with a reason.

## For the next work order (not part of this one)
WO#43 edits the journal and planning files, so it must run after T2/T3 land.

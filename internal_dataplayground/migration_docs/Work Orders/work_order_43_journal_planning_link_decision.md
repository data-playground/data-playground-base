# Work Order #43 — Journal ↔ Planning Link: Assess, Decide, Then Change

*`save_entry()` in `domains/journal/routers/journal.py` links a journal entry to its
weekly plan day through a function-local import of `domains.planning.models`, wrapped in
`try/except Exception: pass`. That is not the string-`relationship()` pattern GOVERNANCE
§2.2 sanctions for cross-domain links. WO#6, #10 and #25 all left it alone on purpose.
This work order decides what to do with it. Two phases; do not collapse them.*

---

## ROLE
You are a refactoring engineer who first assesses and recommends, then — only after the
owner chooses — implements. You respect that this is a deliberate, previously reviewed
exception, not an oversight.

## HARD BOUNDARIES
- **Phase 1 writes no code.** Phase 2 starts only after the owner chooses an option.
- **Privacy boundary (absolute):** `JournalEntry.content`, `gratitude`, and `challenges`
  must never reach an external AI call or any new code path. Carry every existing privacy
  comment verbatim. Only numeric `mood_score`/`energy_score` feed synthesis.
- A journal save must not start failing because of the plan link unless the owner
  explicitly chooses that. Preserve "link failure never breaks the save" by default.
- Domain `models.py` files must not import each other (GOVERNANCE §2.2); if a real
  relationship is chosen it uses string class names.
- Run after WO#42 (it edits the same journal and planning files).

## HANDLING PRE-EXISTING BUGS DISCOVERED DURING VERIFICATION
1. Do NOT fix — out of scope by default.
2. Reproduce against the pre-change baseline to confirm it is not a regression.
3. Report under Notes with enough detail to file a ticket.
4. Mark the related criterion ⚠️, not ❌, with a one-line explanation.

## WORKING METHOD
Phase 1 report first. Stop. Wait for the owner. Then Phase 2.

## OUTPUT FORMAT
Phase 1: findings, options with trade-offs, recommendation, open questions.
Phase 2: files created/moved/edited, acceptance results, notes.

## ROLLBACK
Phase 1: nothing. Phase 2: `git checkout` touched files; revert any migration you did
not apply.

---

## PHASE 1 — Assess
1. Read `save_entry()` and everything the linking block does: which plan, which day,
   what it writes (expected: `WeeklyPlanDay.journal_entry_id`).
2. Confirm in `domains/planning/models.py` whether `WeeklyPlanDay.journal_entry_id` is
   a plain `ForeignKey("journal_entries.id")` with no `relationship()`.
3. Determine whether `except Exception: pass` is hiding failures: add a read-only look at
   logs or reason from the code about which exceptions are expected (no plan, no matching
   day) versus unexpected (import error, DB error).
4. Check that `planning` is fully migrated and registered (see WO#36 results).
5. Present options with costs:
   - **Option A — real `relationship()`:** requires touching both domains' models (joint
     work, per the `blog` + `code_intel` precedent); schema unchanged if the FK exists.
   - **Option B — keep the direct import but make it top-level**, replace the blanket
     `except` with a narrow, logged one.
   - **Option C — leave as is and document it** as a deliberate exception in GOVERNANCE
     §2.2.
6. Recommend one, with reasoning. **Stop and wait.**

## PHASE 2 — Implement (only the chosen option)
- A: add the string-based relationship on the owning side, confirm both `models.py` are
  imported before first query (WO#36's check), run `configure_mappers()`.
- B: move the import to module level, narrow the exception handling and log what is
  swallowed; keep save semantics.
- C: write the documentation change as a proposed GOVERNANCE text (WO#46 applies it).
- For A/B: exercise `save_entry()` with a confirmed plan day existing for today and
  confirm `journal_entry_id` is set; also with no plan day (save still succeeds).

## ACCEPTANCE CRITERIA
- [ ] Phase 1 report delivered with no code changed; owner choice recorded.
- [ ] Privacy comments confirmed verbatim after any edit; no private field referenced
  anywhere new.
- [ ] Save succeeds with and without a plan day; linking verified (or ⚠️ if no live DB).
- [ ] `configure_mappers()` clean (Option A).
- [ ] No other journal or planning behavior changed.

## For the next work order (not part of this one)
If Option C is chosen, WO#46 carries the documentation edit.

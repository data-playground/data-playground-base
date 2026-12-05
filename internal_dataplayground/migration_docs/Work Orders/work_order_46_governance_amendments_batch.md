# Work Order #46 — GOVERNANCE.md Amendment Batch

*Several rules and corrections have accumulated in postmortems without being written
into the governing document. This work order folds them in as one coherent pass, so
GOVERNANCE.md is edited once rather than piecemeal (WO#24 §5.2 made the same point).
Documentation only.*

---

## ROLE
You are a technical writer and governance editor. You make `GOVERNANCE.md` match
decisions already taken and facts already verified. You do not invent new rules.

## HARD BOUNDARIES
- Edit only `migration_docs/GOVERNANCE.md`. No code, no other documents.
- **§2.3 is out of scope** — WO#44 rewrites it. Do not touch it.
- Every rule you add must cite the work order or postmortem it came from. A rule
  without a source is not added.
- Items marked **[owner decision]** are written only after the owner answers; ask first.
- Do not renumber sections. New material is appended as sub-sections or inside existing ones.
- Do not record soccer/NBA schema details; those adjustments are handled separately.
  General lessons drawn from them are in scope.

## HANDLING PRE-EXISTING BUGS DISCOVERED DURING VERIFICATION
1. Do NOT fix — out of scope by default.
2. Reproduce against the pre-change baseline to confirm it is not a regression.
3. Report under Notes with enough detail to file a ticket.
4. Mark the related criterion ⚠️, not ❌, with a one-line explanation.

## WORKING METHOD
Ask the owner the decision questions (Step 1) up front. Then edit. Finish with a unified
diff and the amendment-log entry.

## OUTPUT FORMAT
1. Files edited  2. The diff  3. Amendment-log entry  4. Decisions recorded  5. Notes

## ROLLBACK
`git checkout migration_docs/GOVERNANCE.md`.

---

## SCOPE
`migration_docs/GOVERNANCE.md`. Read: postmortems cited below, `docker-compose.yml`,
the real `airflow/dags/` tree, WO#41's final line-count results.

## STEPS
1. **Ask the owner (and wait):**
   - **[owner decision] DAG imports of `services/`.** §2.2 says DAGs never import
     `services/`, but `life_os_weekly_synthesis.py` imports `services.ai` directly
     (WO#13) and DAG-imported agents import `services.ai` too. Is `services.ai` a
     permitted exception? If yes, §2.2 is amended to state it exactly; if no, a
     follow-up work order must be drafted to remove the imports.
   - **[owner decision] Domain helper modules.** May a domain keep non-model helper
     modules (`formatting.py`, `rss_ingest.py`, lineup helpers) beside `models.py`, and may
     DAGs import them? If yes, §2.1 is amended.
2. **§2.1.** Add domain-local helper modules, `fixtures/`, and `tests/` to the documented
   structure if confirmed; state the DAG-import rule that applies to them.
3. **§2.5.** Refresh "Current state" to the real tree: list every `airflow/dags/<domain>/`
   subfolder that exists now, record whether the two former flat DAGs have moved, and
   keep the WO#31 agents note.
4. **§1.2.** Replace the stale "exceeded it at time of writing" list with the real lint
   result (from WO#41 Step 1), name the accepted exceptions and the reason for each, and
   state the CI-gate status truthfully.
5. **§4.3 template.** Promote the "candidate additions" paragraph into the template
   proper: a `main.py`-registration Step 0 for router splits (WO#28, #29, #30); an explicit
   shadowing check, not just exact-path collision (WO#23); a pre-check that pinned
   function sets can actually satisfy a line ceiling (WO#24, #28).
6. **§4.5 / authorization.** Add the authorization-trail rule: overriding any explicit
   HARD BOUNDARY or "do not fix" instruction requires the owner's verbatim words quoted in
   the postmortem (the WO#29 standard; WO#26 lacked it).
7. **§4.4 verification discipline.** Add that "included unmodified" and "confirmed" claims
   must be independently diffed (WO#15, #17, #20), and that sandbox-only verification must
   be marked ⚠️ rather than ✅ (WO#38's matrix and WO#35's `AIRFLOW_SECRET_KEY` case).
8. **New sub-section: schema and parser lessons** (from WO#34 §9.9, stated generally):
   parsers are validated against a real captured payload, not documentation; enum maps
   come from an authoritative source, not inference; "fetch once and lock" is verified by
   state, not by a flag, and prefers a rolling window; run `alembic heads` before writing
   any migration; run migrations before deploying models that need their columns; give
   raw-payload tables a stated retention policy.
9. **§3.2, §5, front-matter.** Update the front-matter status line, and bring §5's open-item
   list up to date.
10. **§6 amendment log.** Add one entry covering the whole batch.

## ACCEPTANCE CRITERIA
- [ ] Owner answers recorded verbatim for both decision questions.
- [ ] Every added rule cites its source work order or postmortem.
- [ ] §2.3 byte-identical before and after (diff proves it).
- [ ] No section renumbered; no non-GOVERNANCE file touched.
- [ ] §1.2 figures match the real lint output, not earlier estimates.
- [ ] Amendment-log entry added.

## For the next work order (not part of this one)
If the owner rules that DAGs may not import `services.ai`, a work order to remove those
imports is required; this one only documents the rule.

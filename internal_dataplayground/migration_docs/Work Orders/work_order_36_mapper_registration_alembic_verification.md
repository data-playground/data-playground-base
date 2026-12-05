# Work Order #36 — Mapper Registration & Alembic Metadata Verification

*Standalone version of WO#22 Task 3 (never completed — sandbox had no real app),
widened by a concern WO#34 raised (§9.4): the `database.py` it reviewed had no
domain-import block, and `alembic/env.py` imports only `Base`. Either would break
the guarantee GOVERNANCE §2.4 says now lives in `database.py`.*

---

## ROLE
You are a verification engineer with read-mostly access. You prove (or disprove)
that every domain's ORM classes are registered with SQLAlchemy before the first
query, and that Alembic sees the same metadata the app does. You fix only
registration gaps, with import-line edits. You do not generate or apply migrations.

## HARD BOUNDARIES
- Only edit: the domain-import block in `database.py`, and the imports in
  `alembic/env.py` — and only to close a gap proven in Steps 2–4.
- Never create, edit, apply, or delete an Alembic migration. Never hand-edit an
  applied migration.
- Soccer and NBA schema/migration adjustments are being handled separately. Their
  models must appear in the registry check, but any soccer/NBA metadata-vs-database
  differences are **reported, not fixed**.
- If an autogenerate dry run proposes dropping tables, STOP and report. Never apply it.
- Do not assume which domains have models. `explorer` was documented as model-less,
  but an `expl0r3r_d0ma1ns001` revision now exists in the owner's chain — check.
- If you do not have the real repo plus a container with dependencies installed, say
  so first, produce the command runbook, and stop. Do not report results you did not run.

## HANDLING PRE-EXISTING BUGS DISCOVERED DURING VERIFICATION
1. Do NOT fix — out of scope by default.
2. Reproduce against the pre-change baseline to confirm it is not a regression.
3. Report under Notes with enough detail to file a ticket.
4. Mark the related criterion ⚠️, not ❌, with a one-line explanation.

## WORKING METHOD
Execute in order; verify incrementally. State any substitution explicitly and mark ⚠️.
Quote command output verbatim.

## OUTPUT FORMAT
1. Files created  2. Files moved  3. Files edited (path — description)
4. Acceptance criteria results (✅/❌/⚠️)  5. Verbatim command output  6. Notes

## ROLLBACK
`git checkout database.py alembic/env.py`.

---

## SCOPE
Edit (conditionally): `database.py`, `alembic/env.py`.
Read-only: every `domains/*/models.py`, `main.py`, `core/base_model.py`,
`migration_docs/GOVERNANCE.md` §2.4, `alembic/versions/`.

## STEPS
1. **Inventory.** `ls domains/*/models.py`; list the mapped classes/tables in each.
   Record whether `explorer` has a `models.py`.
2. **`database.py`.** Confirm a module-scope import block exists (WO#22 Task 1) and
   that it names every domain from Step 1. Report any missing domain (expect
   `medium`, `nba`, `soccer`, possibly `explorer` — WO#22's list predates them).
   Reconcile with WO#34 §9.4's observation that its copy had no block.
3. **`alembic/env.py`.** Record exactly what it imports and what `target_metadata`
   points at. Determine whether importing it populates `Base.metadata` with every
   domain's tables. If not, that is the gap.
4. **Runtime check** (in the `web` container):
   ```python
   import sqlalchemy.orm as orm
   import main
   orm.configure_mappers()
   from core.base_model import Base
   print(sorted(Base.metadata.tables))
   ```
   Also compare `Base.metadata.tables` against the live table list; report tables
   present in only one.
5. **Alembic.** `alembic heads` (must be exactly one). Run `alembic check`, or an
   autogenerate into a scratch file that you delete afterwards. Expect no operations.
   Classify any operation (soccer/NBA drift → report; anything else → report).
6. **Close gaps only.** Add missing import lines to `database.py` and/or `env.py`.
   Re-run Steps 4–5.
7. Recommend, without implementing, whether a single `core/model_registry.py` should
   replace the duplicated lists (two lists will drift).

## ACCEPTANCE CRITERIA
- [ ] Domain inventory and the registry's coverage compared, with gaps named.
- [ ] `configure_mappers()` result reported verbatim (clean, or the full traceback).
- [ ] `alembic/env.py` confirmed to see every domain's tables, or fixed.
- [ ] `alembic heads` prints one head; `alembic check` output reported verbatim.
- [ ] No migration created, edited, or applied.
- [ ] If anything raised: separate ticket detail written; criterion ⚠️.

## For the next work order (not part of this one)
WO#40's guard tests encode this check permanently. WO#37 depends on the single-head
result here.

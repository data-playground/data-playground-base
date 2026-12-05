# Work Order #40 — Test Harness & Architectural Guard Tests

*A formal pytest suite has been "planned after the migrations" since WO#3. The
migrations are done. Several real bugs in this program were exactly the kind a small
automated check catches: a router imported but never registered (WO#30), route
shadowing across files (WO#23), a missing mapper import (WO#36), an over-limit router
(WO#19–30). This work order builds the harness and those guard tests — not per-domain
feature tests.*

---

## ROLE
You are a test engineer adding a minimal, fast, dependency-light safety net. You
encode rules this project already states as automated checks. You do not change
application behavior.

## HARD BOUNDARIES
- Add files under `tests/` (plus pytest config) only. Do not edit application code.
  If a guard test fails against current code, that is a **finding to report**, not
  something to fix here.
- No live database, network, or API key may be required. In-memory SQLite only.
- Do not modify or delete existing tests (e.g. `domains/medium/tests/`, DAG tests).
  Check for existing pytest config first and extend it; do not replace it.
- Do not add a CI workflow. Ask the owner which CI system exists (GitHub Actions is
  the only tool named anywhere in the docs); if confirmed, a workflow may be added as
  a clearly separate commit.
- Pin framework versions to whatever `requirements.txt` pins. Earlier sandboxes broke
  on the `TemplateResponse(name, ctx)` calling convention with newer Starlette — do
  not "fix" the app; use the repo's pinned versions.

## HANDLING PRE-EXISTING BUGS DISCOVERED DURING VERIFICATION
1. Do NOT fix — out of scope by default.
2. Reproduce against the pre-change baseline to confirm it is not a regression.
3. Report under Notes with enough detail to file a ticket.
4. Mark the related criterion ⚠️, not ❌, with a one-line explanation.

## WORKING METHOD
Build the harness (Step 2), then each guard test, running it after writing. A guard
test is only done once you have seen it fail against a deliberately broken input (a
"negative control"), as WO#23 did for route order.

## OUTPUT FORMAT
1. Files created  2. Files moved  3. Files edited (expected: pytest config only)
4. Acceptance criteria results  5. Test run output  6. Findings (failures vs. current repo)

## ROLLBACK
Delete `tests/architecture/` and any config lines you added.

---

## SCOPE
Create: `tests/conftest.py`, `tests/architecture/test_*.py`, `tests/README.md`.
Edit (conditionally): `pytest.ini`/`pyproject.toml`.
Read-only: everything else; `scripts/check_router_line_limits.py`.

## STEPS
1. **Discover.** Existing pytest config, test locations, `requirements.txt` pins.
2. **Harness (`conftest.py`).** In-memory SQLite engine via aiosqlite; a `BigInteger`
   to `Integer` variant for SQLite only (BigInteger primary keys do not autoincrement
   there — recorded in WO#5's postmortem §5.2) applied in the fixture, **not** the models.
3. **Guard tests** (each with a negative control):
   - **Mapper registration:** import `main`, call `configure_mappers()`, assert every
     `domains/*/models.py` module is imported and its tables are in `Base.metadata`
     (encodes WO#36).
   - **Router registration completeness:** parse `main.py` with `ast`; every
     `from domains.*.routers import ...` module that defines an `APIRouter` must have
     each router object passed to `include_router` (encodes WO#30). Handle modules
     exporting more than one router.
   - **Route shadowing:** build the route table from the app; fail if an
     earlier-registered parametric route (`/{id}`) would match a later literal path
     for the same method (encodes WO#23). Implement generally — do not hard-code habits.
   - **Duplicate routes:** no repeated `(method, path)`.
   - **Router line limit:** every file under `domains/*/routers/` is ≤ 300 lines
     (reuse the lint script's counting). Allow a small, named exceptions list for the
     files the owner chose to accept (`ci_files.py`, `media*.py` — see WO#41).
   - **DAG boundary:** parse every file under `airflow/dags/**` with `ast`; fail on
     imports of `models`, `database`, `routers.*`, `domains.*.routers.*`,
     `domains.*.models`. Treat `services.ai` as an **allowlisted import pending the
     owner's decision in WO#46**, and list every occurrence in the report.
   - **Toast singleton:** exactly one `id="toast"` in `templates/` + `domains/*/templates/`
     and one `function showToast(` definition (the WO#17 checks).
   - **Template resolution:** every `TemplateResponse("name.html", ...)` literal resolves
     through the `ChoiceLoader`.
4. **Run and report.** Run the suite against the repo as it stands. Any failure is a
   finding; do not edit application code to make it pass.
5. **README.** One page: how to run, what each guard encodes (cite the WO), how to add
   an exception, and how to add a new domain to the guards.

## ACCEPTANCE CRITERIA
- [ ] `pytest tests/architecture` runs with no network, DB server, or API keys.
- [ ] Each guard test has a demonstrated negative control (shown failing on bad input).
- [ ] Current-repo failures are listed as findings, not patched.
- [ ] No application file modified.
- [ ] README documents the exceptions list and why each entry exists.

## For the next work order (not part of this one)
A follow-up can add per-domain endpoint smoke tests on top of this harness. WO#41's
accepted line-count exceptions feed the exceptions list.

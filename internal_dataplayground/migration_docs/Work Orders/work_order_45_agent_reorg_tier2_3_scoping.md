# Work Order #45 — Agent Reorganization Tiers 2 & 3: Scoping Analysis (No Code)

*WO#31 moved only the DAG-only agent modules. Tier 2 (`recipe_agents.py`,
`weekly_agents.py` — consumed by routers, arguably misplaced under `airflow/agents/`) and
Tier 3 (`blog_agents.py` — consumed by DAGs and routers at once, cannot move
incrementally) were deliberately left unscoped. This work order produces the analysis
that a later move work order would be drafted from. Nothing is moved here.*

---

## ROLE
You are an analyst. You build a current, evidence-based consumer map and recommend
destinations and a move strategy. You write a report. You change no code.

## HARD BOUNDARIES
- **No code changes of any kind.** Output is one report file.
- Do not draft the move work orders; recommend their shape.
- Treat existing statements (Track D analysis, WO#31 postmortem) as hypotheses; re-verify
  against the repo as it is now. The repo has changed since (soccer, NBA, medium).
- Respect GOVERNANCE §2.2: DAGs do not import models/database/routers; FastAPI side must
  not be broken by any proposal.

## HANDLING PRE-EXISTING BUGS DISCOVERED DURING VERIFICATION
1. Do NOT fix — out of scope by default.
2. Reproduce against the pre-change baseline to confirm it is not a regression.
3. Report under Notes with enough detail to file a ticket.
4. Mark the related criterion ⚠️, not ❌, with a one-line explanation.

## WORKING METHOD
Evidence first (grep-backed maps), then options, then a recommendation with explicit
trade-offs and a risk rating per tier.

## OUTPUT FORMAT
`migration_docs/track_D_agent_reorg_tier2_3_analysis.md` containing:
1. Current consumer map (module × consumer × kind: DAG / router / service / test)
2. Per-module findings
3. Options with risks
4. Recommendation and proposed work-order breakdown
5. Open questions for the owner

## ROLLBACK
Delete the report file.

---

## SCOPE
Read-only: `airflow/agents/**`, `airflow/dags/**`, `domains/**` (routers, services,
helper modules), `services/**`, `routers/**`, `tests/**`.
Create: the one report file.

## STEPS
1. **Consumer map, regenerated.** For `recipe_agents.py`, `weekly_agents.py`,
   `blog_agents.py` (and `email_client.py`, which WO#31 left at the top level): every
   importer, whether the import is top-level or inside a function, and whether it is a
   DAG, a router, a service, or a test.
2. **Tier 2 questions.** Which routers import `recipe_agents.py` and `weekly_agents.py`?
   Does any DAG? If routers only, what is their relationship to the Airflow layer —
   should they live under their domain (`domains/recipes/…`, `domains/planning/…`) or
   stay as shared agents? Note the newer precedent: medium and soccer keep helper modules
   (`rss_ingest.py`, `lineup_helpers.py`) inside their domain, and DAGs call into them —
   confirm the actual import paths those DAGs use and whether that is compatible with
   GOVERNANCE §2.2.
3. **Tier 3 questions.** `blog_agents.py`: list every DAG consumer and every router
   consumer (WO#27 says blog routers do not import it; verify). Can it be split by
   consumer (blog vs code_intel functions — the original WO#2 observation) before any
   move? What would an atomic single-commit move touch?
4. **Interaction with WO#44.** Record what its async/provider findings imply for
   recipe and weekly agents.
5. **Options.** For each tier: (a) leave in place, (b) move under `airflow/agents/<domain>/`,
   (c) move into the owning domain, (d) split first, move second. Rate effort and risk;
   state what verification each needs (list-import-errors, grep, boundary test).
6. **Recommendation.** Which options, in what order, and the shape of each follow-up work
   order (scope, boundaries, acceptance checks). Flag anything that needs an owner decision.

## ACCEPTANCE CRITERIA
- [ ] Consumer map regenerated from the current repo, not copied from earlier documents.
- [ ] Every importer classified (DAG/router/service/test) with file path.
- [ ] Each tier has at least two compared options and a stated risk.
- [ ] Open questions for the owner are explicit and numbered.
- [ ] No file other than the report was created or modified.

## For the next work order (not part of this one)
Follow-up move work orders are drafted only after the owner reviews this report.

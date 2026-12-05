# Work Order #44 — AI Service Layer Closeout (Verify Foundation, Audit Callers, Rewrite §2.3)

*Six work orders (WO#11–16) built on `services/ai/base.py`, `keys.py` and `__init__.py`
files that earlier sessions only ever saw as reconstructed stubs. The WO#14 and WO#15
postmortems say those stubs carry "RECONSTRUCTED STUB — VERIFY AGAINST THE REAL FILE"
headers. This work order checks the real files, re-runs the caller checks against them,
audits the known loose ends, and finally rewrites GOVERNANCE §2.3's stale prose.*

---

## ROLE
You are a verification-first engineer. Part A proves the foundation is real and
correct. Part B closes the specific loose ends WO#11–16 listed. You fix only what a
part names; everything else is reported.

## HARD BOUNDARIES
- **Part A before Part B.** If Part A finds the real files differ materially from what
  callers assume, STOP and report before touching callers.
- No change to prompts, schemas, model IDs, retry timing, or provider behavior.
- `finance_upload.py`'s `google-genai` SDK call stays an intentional, documented exception.
- The pre-existing duplicate `_estimate_tokens()` definition in `blog_agents.py` is
  **reported, not fixed** (standing policy; ticket text only).
- `_CEREBRAS_INTER_REQUEST_SLEEP` is deleted only if the owner confirms it is vestigial.
- Do not edit GOVERNANCE.md outside §2.3 (WO#46 owns the rest).
- Without the real repo and a container, say so first and stop after producing commands.

## HANDLING PRE-EXISTING BUGS DISCOVERED DURING VERIFICATION
1. Do NOT fix — out of scope by default.
2. Reproduce against the pre-change baseline to confirm it is not a regression.
3. Report under Notes with enough detail to file a ticket.
4. Mark the related criterion ⚠️, not ❌, with a one-line explanation.

## WORKING METHOD
Capture request shapes with a mocked HTTP layer, as WO#11 §1.3 describes: baseline,
migrated, programmatic diff, grep sweep. Quote results.

## OUTPUT FORMAT
1. Files created  2. Files moved  3. Files edited  4. Acceptance criteria by part
5. Evidence (diffs, captures)  6. Notes

## ROLLBACK
`git checkout` on touched files; delete any newly created files.

---

## SCOPE
Read: `services/ai/**`, every caller (`job_agents`, `recipe_agents`, `weekly_agents`,
`blog_agents`, `workout_plan_ai_generator`, `media_recommend`/`_recommend_pipeline`,
`finance_upload`, `life_os_weekly_synthesis`), `Dockerfile.airflow`, `requirements.txt`,
tests/CI config.
Edit (Part B only): `blog_agents.py` (named items), `migration_docs/GOVERNANCE.md` §2.3,
`services/ai/README.md` if a statement is found wrong.

## PART A — Verify the foundation
1. `grep -rn "RECONSTRUCTED STUB" services/`. If a header is present, the stub shipped.
   Run `git log --follow` on all three files and report who wrote what and when.
2. Read the real `base.py` (`post_with_retry`: 429/503 handling, backoff schedule,
   timeout parameter), `keys.py` (`get_provider_key`: missing key raises or returns
   `None`?), and `__init__.py` (exports). Diff against what each caller's postmortem
   assumed.
3. Re-run the mocked request-shape checks for every caller, including the WO#16
   dispatcher (`call_ai_text`/`call_ai_json`) and vision call.
4. Re-run WO#15's eight Cerebras retry scenarios against the **installed**
   `cerebras-cloud-sdk` (not a fake). Record its version; it is unpinned in
   `Dockerfile.airflow`. Recommend a pin.

## PART B — Audit and close loose ends
5. **Async audit.** List every call to `call_gemini_*`, `call_gemma_json`,
   `call_groq_text`, `call_cerebras_text`, `call_ai_*` inside an `async def`. Sync
   `requests` plus `time.sleep` there blocks the event loop. WO#13 wrapped only two
   (`generate_plan`, `generate_recommendations`). **Check `recipe_agents.py` carefully:**
   WO#7 (Part B) made its agent functions `async def` using `httpx`, while WO#12 routed
   them through sync `services.ai` functions — determine the real current state. Wrap
   findings with `asyncio.to_thread(...)` at the call site, one change each, listed.
6. **Provider references outside `services/ai/`.** Repo-wide grep for provider names,
   API-key variables and hard-coded model IDs. Hits that are not a caller or the SDK
   exception are findings.
7. **Tests/CI.** Grep for deleted symbols (`_gemini_flash`, `_gemini_flash_json`,
   `_gemini_key`, `_groq_llama`, `_groq_key`, `_cerebras`, `_cerebras_key`,
   `_CEREBRAS_BACKOFF`, `_CEREBRAS_QWEN3`, `_CEREBRAS_LLAMA33`) and the old positional
   `call_gemini_json(system, prompt, schema, …)` signature.
8. **`blog_agents.py` leftovers.** Remove the stray comment "Add this constant near the
   top…" above `_CEREBRAS_INTER_REQUEST_SLEEP`. Ask the owner whether that constant is
   vestigial (`life_os_code_improve.py` has its own `INTER_REQUEST_DELAY_SEC`); delete only
   on confirmation. Write ticket text for the duplicate `_estimate_tokens()`. Correct the
   "definition of done" grep expectation: `grep -n "^def _"` also legitimately returns
   `_summarize_recent_difficulties` and `_validate_difficulty_distribution`.
9. **Dependencies.** Decide, with evidence, whether `google-genai==1.66.0` stays (it
   should — `finance_upload.py` uses it). Report any unused provider SDKs.
10. **DAG-to-`services.ai` question.** List DAGs that import `services.ai` directly
    (`life_os_weekly_synthesis.py`) or via agents. Report only; the owner rules in WO#46.
11. **GOVERNANCE §2.3.** Rewrite the "Current state" paragraph to reality: callers
    migrated, providers in `services/ai/providers/`, `finance_upload.py` as a documented
    exception, resolution of the "five vs six" count (state which files the six were,
    based on the evidence you found). Remove the "Known staleness" callout added earlier.

## ACCEPTANCE CRITERIA
- [ ] Step 1 result reported: stubs present or absent in the real repo, with git history.
- [ ] Every caller's request shape re-verified against the real foundation (or ⚠️ stated).
- [ ] Cerebras retry scenarios run against the installed SDK; version recorded.
- [ ] Async audit lists every call site with a verdict; each fix is a separate, minimal change.
- [ ] No change to prompts/models/timing; only the items named above edited.
- [ ] §2.3 rewritten; no other GOVERNANCE section touched.

## For the next work order (not part of this one)
WO#45 scopes the remaining agent-module tiers and uses Step 5's async findings.

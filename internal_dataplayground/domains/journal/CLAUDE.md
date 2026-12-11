# domains/journal/ — privacy boundary

Loaded when working under `domains/journal/`. Root rules in `/CLAUDE.md` still apply.

## Hard constraint
`journal_entries.content`, `.gratitude` and `.challenges` are private. They are never
sent to any external AI, and that includes Claude sessions on this repo.
- Do not query or print row contents from `journal_entries`. Schema and code are fine.
- Do not copy real entry text into tests, fixtures, docs, examples or `knowledge/`.
- Do not add any code path that passes those fields to a provider in `services/ai/`.
- Weekly synthesis may use only `mood_score`, `energy_score` and habit/workout counts.

## Behaviour to preserve
- Entries become read-only 24 hours after `created_at`. The router checks `is_locked`;
  the nightly DAG sets it as a cleanup pass.
- One entry per calendar day (`entry_date` is UNIQUE).
- `journal.router` has the `/{date_str}` catch-all, so it must be registered after
  `journal_synthesis.router` in `main.py`.

## Do not change unasked
- `save_entry()` uses a function-local import of `domains.planning.models`. This is a
  tracked open design question (master index item 32), not a bug to tidy.

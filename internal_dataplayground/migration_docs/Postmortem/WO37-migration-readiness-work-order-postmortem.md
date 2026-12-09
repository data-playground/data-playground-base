# WO#37 postmortem: Pending Migration Readiness (Jobs, Recipes, Medium)

**Status:** Closed 2026-12-08. WO#37 acceptance criteria met. T1 applied and verified, with two of its own criteria left open. T2 committed, push pending.
**Window:** 2026-12-06 17:38 to 2026-12-08 (T1 follow-up)
**Audience:** the next agent or session, and WO#47 Step 6 (which depends on the Medium row).
**Sources:** the WO#37 conversation, the T1 postmortem (`T1-postmortem.md`), and the T2 report.

## 1. Outcome in one paragraph
The work order asked whether three long-pending schema items (Jobs unique constraint and two indexes, Recipes `needs_review`, Medium's four migrations) were applied, and to prepare only what was missing. The answer was that nothing needed preparing. Jobs and Medium were already applied and match their models. `needs_review` does not exist in the DB, the model, any migration, or git history, so the WO#7 reference was stale and there was nothing to migrate. WO#37 itself made no DDL, migration or file changes. Two small drifts found along the way became tickets: T1 (`medium_articles.raw_item` lost its `DEFAULT ''`, fixed by migration `m3d1um_d0ma1n005`) and T2 (a wrong Revision ID in a docstring, fixed in commit `c228f95`). The DB head is now `m3d1um_d0ma1n005`, no longer the `r3c0nc1l3_g4ps001` this WO recorded.

## 2. Final state (as verified on 2026-12-06, plus T1)

| Item | Applied? | Evidence |
|---|---|---|
| Single head, DB stamped | Yes | `alembic heads`, `current` and `alembic_version` all `r3c0nc1l3_g4ps001` on 12-06. Now `m3d1um_d0ma1n005 (head)` after T1. |
| Medium `001` to `004` | Yes | All four in `alembic history -i` |
| Medium tables and columns | Yes | Both tables exist; `raw_item`, `content_html`, `summary` are `mediumtext`; `thumbnail_url` is nullable `varchar(1000)`; `tags` is NOT NULL with `CHECK (json_valid(tags))` intact |
| Jobs unique constraint and both indexes | Yes | `SHOW INDEX FROM linkedin_jobs` lists `uq_linkedin_jobs_source_external_ref`, `ix_linkedin_jobs_fit_score_id`, `ix_linkedin_jobs_search_date` |
| Jobs duplicate pre-check | Clean | Query returned zero rows |
| Recipes `needs_review` | n/a | Absent from the DB, `domains/`, `alembic/versions/` and `git log -S` |
| `medium_articles.raw_item` default | Fixed by T1 | Was `NOT NULL` with no default; now `DEFAULT ''` after `m3d1um_d0ma1n005` |

## 3. Timeline
- **12-06 17:38.** Work order received. No DB access from the agent side, so the agent traced the chain from the attached files only (one head in the files, `r3c0nc1l3_g4ps001`) and gave the owner read-only commands.
- **12-06 20:20.** Owner ran the commands. `alembic heads` worked. `current` and `history` crashed because they were run on the host, where the system SQLAlchemy is 1.x. The SQL was pasted into bash. Grep for `needs_review` found nothing.
- **12-06 20:22 to 20:23.** `docker exec ... db` failed (container is `life_os_db`). A `<DBCONTAINER>` placeholder was copied literally. Fixed on the third attempt.
- **12-06 20:23 to 20:25.** `SHOW INDEX`, `SHOW COLUMNS`, the duplicate check and `SHOW CREATE TABLE` all came back clean. `raw_item` showed `Default NULL`, and the JSON CHECK on `tags` survived.
- **12-06 20:26.** Tickets T1 and T2 written for the two out-of-scope findings.
- **12-07.** T2 fixed (`c228f95`, one line). T1 migration was drafted, then re-parented to the wrong revision (see section 5).
- **12-08.** T1 corrected, backed up, applied and verified. WO#37 closed.

## 4. The tickets

**T2 (docstring).** `b80965cfe3ac_dynamic_categories.py` had `Revision ID: b80965cfe3ab` in its header; the code variable was correct. Fixed with a one-line docstring edit to an applied migration, which the owner approved explicitly because the work order forbids editing applied migrations. `alembic heads` was identical before and after. Remaining: push, and tick the criteria. Evidence was reported as a summary, not raw output.

**T1 (`raw_item` default).**
- *Problem:* `m3d1um_d0ma1n002` added `raw_item` NOT NULL with `server_default=''`; the live DB later showed no default, so a raw INSERT omitting it would fail under strict mode.
- *Suspected cause, not reproduced:* `m3d1um_d0ma1n004` widened the column with `alter_column` and no `existing_server_default`, which Alembic renders as a full `MODIFY COLUMN` that drops unrestated defaults.
- *Fix:* `m3d1um_d0ma1n005`, rendered SQL `ALTER TABLE medium_articles ALTER COLUMN raw_item SET DEFAULT ''` (metadata only). Applied after a 45.8 MB backup; verified with `SHOW CREATE TABLE`.
- *Audit:* the only writer, `life_os_medium_ingest.py`, always supplies `raw_item`, so nothing was ever broken in practice.
- *Open:* root cause not reproduced, downgrade never run.

## 5. What went wrong

**In the WO#37 session**
1. **Commands that could not work as written.** The first read-only command block was a bash block with a comment saying "inside the life_os_web container", with no `docker exec`. The owner ran it on the host and hit the SQLAlchemy 1.x import error. The SQL block was likewise plain text with no client invocation. Cost: three round trips.
2. **Guessed names.** The container name `db` was guessed, and a `<DBCONTAINER>` placeholder was left in a command. The real name was one `docker ps` away. The same mistake repeated in T1.
3. **Two statements in my first report were wrong.** I wrote that the Medium revisions "sit before the soccer and NBA revisions"; the chain actually interleaves them (`m3d1um_001` sits between `nb4_d0ma1n001` and `s0cc3r_l1n3ups001`, and so on). I also said the Jobs indexes were "probably not applied yet", a guess, when the DB turned out to be stamped at the migration that creates them. Neither affected the outcome, but both were presented without evidence.
4. **Recipes branch B was assumed.** The owner was asked to choose A or B and ran the suggested `git log -S` instead, which returned nothing. Treating B as confirmed was a reasonable inference from four independent absences, but the owner never explicitly said so.
5. **Weak evidence for "soccer/NBA untouched".** `git diff --stat` shows only unstaged changes to tracked files. It does not cover untracked files or commits. It was the check the work order named, so it was accepted, but it is thinner than it sounds.
6. **Credentials printed into the chat.** The `MARIA_DB` JSON was echoed in the terminal and pasted. The password value shown was `x`, likely redacted. If it was real, rotate it.

**In the T1 session (from the T1 postmortem)**
7. **Wrong parent revision.** `b80965cfe3ac` was accepted as "the latest alembic version" on the owner's say-so, and the migration was re-parented onto it. It was an old revision with a child. Applying it would have created two heads. Caught before apply by `alembic heads` on the server.
8. **Stale file in the repo.** After the parent was corrected, the repo still held the old file. Caught only because the `--sql` preview named the wrong parent.
9. **Four failed backup attempts.** Causes: `docker exec` without a TTY cannot answer `-p`; assumed env var names (`MARIADB_*` vs the real `MYSQL_*`); assumed schema name (`maria_db` vs `jobs`); and redirects that left 0-byte and 863-byte "backups" that looked real until checked.
10. **Acceptance criteria not ticked falsely.** To the T1 session's credit, the two undone criteria (scratch repro and downgrade test) were left open rather than ticked.

## 6. What worked
- Establishing state before preparing anything. It prevented unneeded migrations and exposed the stale Recipes premise.
- Running `alembic heads` and `alembic current` on the real environment, and the `--sql` preview before applying.
- Checking the JSON `CHECK` on `tags` instead of assuming WO#50 preserved it.
- Keeping out-of-scope findings as tickets instead of fixing them inside the WO, per the work order's rules.
- Backup first, with the size, header and INSERT count checked before trusting it.

## 7. Open items
1. **T1:** reproduce `002` then `004` on a scratch DB and compare `SHOW CREATE TABLE` after each. If the default is already missing after `002`, the stated cause is wrong.
2. **T1:** test the 005 downgrade on scratch.
3. **T1 file hygiene:** run `grep -n "Revises\|down_revision" alembic/versions/m3d1um_d0ma1n005_restore_raw_item_default.py`. The parent was fixed with `sed`, so the docstring `Revises:` line may still name `b80965cfe3ac`. This is the same class of problem as T2.
4. **Commit and push:** `c228f95` (T2), the 005 migration, and the two T1 docs. Keep `medium_articles_backup_2026-12-08.sql` out of git (add to `.gitignore` or delete after a week).
5. **Optional:** enable `compare_server_default=True` in `alembic/env.py` so this drift is visible (scope separately; the first autogenerate will be noisy).
6. **Optional:** record `life_os_web`, `life_os_db`, schema `jobs` and the `MYSQL_*` variable names in the README so the next session doesn't rediscover them.
7. **Optional:** sweep other migration docstrings for Revision ID mismatches (T2 did not audit them).
8. **Credentials:** rotate the DB password if the value pasted in chat was real.

## 8. Rules for the next agent
1. Take the head from `alembic heads` on the real environment. Never infer it from file names, Create Dates or a description.
2. Before applying, confirm the first line of the `--sql` preview names the expected parent.
3. After the owner replaces files, ask for a `grep -n "down_revision\|Revises"` of the replaced file. Check docstrings as well as variables.
4. Read the compose file and `docker ps` for real container, schema and variable names. Use real values, never placeholders.
5. Give every shell command with its full invocation (`docker exec ...`), and put SQL either in a file run via the client or clearly labelled as client-prompt input.
6. Run alembic inside `life_os_web`, not on the host.
7. After any redirected dump, check size, first lines and `INSERT INTO` count.
8. State inferences as inferences. Tick only criteria that were actually done.
9. WO#47 Step 6 and any later migration must use `m3d1um_d0ma1n005` as the head, after re-running `alembic heads`.

# airflow/dags/soccer/life_os_soccer_ingest.py
"""
Daily FIFA data ingest for the soccer domain (WO#34).

Three tasks, in order:
  1. ingest_fixtures            — pulls fixtures/results for every
                                   watched competition, upserts into
                                   soccer_matches.
  2. ingest_match_details       — fetches /live + /timelines (raw only)
                                   for matches worth refreshing. Makes
                                   FIFA API calls — bounded to the
                                   rolling ingestion window for cost
                                   reasons (see its own docstring).
  3. prune_raw_payloads         — keeps soccer_raw_payloads from growing
                                   without bound: 3 snapshots per match
                                   for match_details/match_events, 1 per
                                   competition for the 'matches'
                                   calendar payloads (see its own
                                   docstring).

A former task that parsed the stored raw payloads into normalized tables
was removed in S4a, because the match page renders from the raw payloads.

Refresh policy. Any single snapshot of a match may be incomplete — a
/live payload captured mid-shootout is the known example — so a match is
never treated as final the first time it looks "finished". Matches
inside the rolling window are refetched on every run until they age out
of it. See postmortem
migration_docs/Work Orders/work_order_34_soccer_domain_postmortem.md.
"""
import sys
import json
import logging
from datetime import datetime, timedelta, date

sys.path.insert(0, '/opt/airflow/project')
sys.path.insert(0, '/opt/airflow/project/airflow')

from airflow import DAG
from airflow.operators.python import PythonOperator

from dag_db import fetch_all, fetch_one, execute
from agents.payload_codec import compress_json
from agents.soccer_agents import (
    fetch_matches, fetch_match_details, fetch_match_events, parse_match_summary,
)

log = logging.getLogger(__name__)

DAG_ID = "life_os_soccer_ingest"

# Rolling window applied on every run after a competition's first
# (keeps the daily job cheap — recent-result corrections + near-term
# schedule, not a full re-pull of history every day). These are only the
# FALLBACK values now — see _get_window_days() below. They're also the
# values the soccer_settings row is seeded with (both in the WO#34
# migration and in SoccerSettings' model-level column defaults), so a
# fresh install behaves identically whether or not that row exists yet.
#
# This SAME window now also governs how far back/forward
# ingest_match_details() reaches to refresh detail data — see that
# function's docstring.
ROLLING_WINDOW_PAST_DAYS = 3
ROLLING_WINDOW_FUTURE_DAYS = 60

# How far ahead ingest_match_details() reaches. Deliberately much shorter
# than the fixtures window: /live and /timelines for a match days away
# hold no lineup or events yet, so fetching them daily for every
# scheduled fixture in the next 60 days only burns API calls and adds
# useless raw rows. A 1-day lookahead catches lineups published before
# kickoff and matches kicking off late in the day. ingest_fixtures() is
# NOT affected.
DETAIL_LOOKAHEAD_DAYS = 1


def _get_window_days() -> tuple[int, int]:
    """
    Reads the user-tunable window from soccer_settings (edited from
    /soccer/settings — see domains/soccer/routers/soccer_settings.py).
    Falls back to the module constants above if the table is empty, so
    this DAG never hard-fails just because the FastAPI app hasn't created
    the settings row yet (e.g. a brand-new install where the DAG's first
    scheduled run happens to fire before anyone has loaded the settings
    page even once).
    """
    row = fetch_one("SELECT window_past_days, window_future_days FROM soccer_settings LIMIT 1")
    if row:
        return row["window_past_days"], row["window_future_days"]
    return ROLLING_WINDOW_PAST_DAYS, ROLLING_WINDOW_FUTURE_DAYS


def _needs_backfill(comp: dict) -> bool:
    """
    True if this competition's configured backfill_from_date reaches
    further back than the earliest match currently on file for it — i.e.
    there's a gap to fill.

    This is re-checked on EVERY run, not just "does this competition have
    zero matches yet" (the original, simpler rule). That distinction
    matters: backfill_from_date is editable after the fact from
    /soccer/settings (e.g. "actually, pull World Cup history back to
    2018 too"), and the old rule would have silently ignored that edit
    forever once a competition already had at least one match. With this
    rule, editing it to an earlier date means the very next run notices
    the gap and pulls the wider range, then settles back to the cheap
    rolling window once the gap closes.

    Used only by ingest_fixtures() for the FIXTURES pull — unrelated to
    the match-detail refetch window used by ingest_match_details().
    """
    backfill = comp["backfill_from_date"]
    if not backfill:
        return False
    earliest_row = fetch_one(
        "SELECT MIN(kickoff_at) AS earliest FROM soccer_matches WHERE competition_id = %s",
        (comp["id"],),
    )
    earliest = earliest_row["earliest"] if earliest_row else None
    if earliest is None:
        return True
    earliest_date = earliest.date() if hasattr(earliest, "date") else earliest
    return earliest_date > backfill


def _store_raw(endpoint: str, fifa_competition_id, fifa_match_id, payload):
    # S1b: write ONLY the compressed copy. The legacy `payload` column is
    # now nullable and is left NULL for new rows (see SoccerRawPayload's
    # docstring); the match page reads it through
    # domains/soccer/match_view.py::_load_latest_raw().
    execute(
        "INSERT INTO soccer_raw_payloads "
        "(endpoint, fifa_competition_id, fifa_match_id, payload_gz) "
        "VALUES (%s, %s, %s, %s)",
        (endpoint, fifa_competition_id, fifa_match_id, compress_json(payload)),
    )


def _upsert_match(competition_row_id: int, parsed: dict):
    """
    Insert-or-update one match by its FIFA composite identity.

    On UPDATE, the match's team names and ids, scores, kickoff, status and
    venue are overwritten with the freshly parsed values.
    """
    if not parsed["fifa_match_id"]:
        return

    existing = fetch_one(
        "SELECT id FROM soccer_matches WHERE fifa_competition_id = %s AND fifa_season_id = %s "
        "AND fifa_stage_id = %s AND fifa_match_id = %s",
        (parsed["fifa_competition_id"], parsed["fifa_season_id"],
         parsed["fifa_stage_id"], parsed["fifa_match_id"]),
    )

    kickoff_at = None
    if parsed.get("kickoff_at"):
        try:
            kickoff_at = datetime.fromisoformat(parsed["kickoff_at"].replace("Z", "+00:00"))
        except (ValueError, AttributeError):
            kickoff_at = None

    if existing:
        execute(
            "UPDATE soccer_matches SET home_team_name=%s, away_team_name=%s, "
            "fifa_home_team_id=%s, fifa_away_team_id=%s, "
            "home_team_score=%s, away_team_score=%s, kickoff_at=%s, "
            "fifa_match_status_code=%s, status_label=%s, venue_name=%s "
            "WHERE id=%s",
            (parsed["home_team_name"], parsed["away_team_name"],
             parsed["fifa_home_team_id"], parsed["fifa_away_team_id"],
             parsed["home_team_score"], parsed["away_team_score"], kickoff_at,
             parsed["fifa_match_status_code"], parsed["status_label"],
             parsed["venue_name"], existing["id"]),
        )
    else:
        execute(
            "INSERT INTO soccer_matches "
            "(competition_id, fifa_competition_id, fifa_season_id, fifa_stage_id, fifa_match_id, "
            "home_team_name, away_team_name, fifa_home_team_id, fifa_away_team_id, "
            "home_team_score, away_team_score, kickoff_at, "
            "fifa_match_status_code, status_label, venue_name) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (competition_row_id, parsed["fifa_competition_id"], parsed["fifa_season_id"],
             parsed["fifa_stage_id"], parsed["fifa_match_id"],
             parsed["home_team_name"], parsed["away_team_name"],
             parsed["fifa_home_team_id"], parsed["fifa_away_team_id"],
             parsed["home_team_score"], parsed["away_team_score"], kickoff_at,
             parsed["fifa_match_status_code"], parsed["status_label"], parsed["venue_name"]),
        )


# ── TASK 1 — FIXTURES / RESULTS ───────────────────────────────────────────────

def ingest_fixtures():
    """
    Pulls fixtures/results for every active watched competition.

    The watch list itself is NOT seeded or managed here — soccer_competitions
    is seeded once by the s0cc3r_d0ma1n001 migration on initial install,
    and from there is entirely self-service via /soccer/settings.
    """
    competitions = fetch_all(
        "SELECT id, fifa_competition_id, name, backfill_from_date "
        "FROM soccer_competitions WHERE is_active = 1"
    )
    today = date.today()
    past_days, future_days = _get_window_days()
    log.info(
        "Ingest window this run: %d days past, %d days future "
        "(from soccer_settings if that row exists, else the module fallback constants)",
        past_days, future_days,
    )

    for comp in competitions:
        if _needs_backfill(comp):
            backfill = comp["backfill_from_date"]
            from_date = backfill.isoformat() if hasattr(backfill, "isoformat") else str(backfill)[:10]
        else:
            from_date = (today - timedelta(days=past_days)).isoformat()
        to_date = (today + timedelta(days=future_days)).isoformat()

        try:
            raw_matches = fetch_matches(comp["fifa_competition_id"], from_date, to_date)
        except Exception as exc:
            log.error("Fixture fetch failed for %s (%s): %s", comp["name"], comp["fifa_competition_id"], exc)
            continue

        _store_raw("matches", comp["fifa_competition_id"], None, raw_matches)

        upserted = 0
        for raw_match in raw_matches:
            try:
                parsed = parse_match_summary(raw_match)
                _upsert_match(comp["id"], parsed)
                upserted += 1
            except Exception as exc:
                log.error(
                    "Failed to parse/upsert one match for %s (raw IdMatch=%s): %s",
                    comp["name"], raw_match.get("IdMatch"), exc,
                )
                continue

        log.info("Ingested %d/%d matches for %s", upserted, len(raw_matches), comp["name"])


# ── TASK 2 — MATCH DETAILS + PLAY-BY-PLAY (raw fetch, API calls) ─────────────

def ingest_match_details():
    """
    Fetches /live + /timelines (raw only) and stores them in
    soccer_raw_payloads.

    REDESIGNED 2026-09-18: refetches EVERY match whose kickoff falls
    between the start of the rolling ingestion window (see
    _get_window_days()) and DETAIL_LOOKAHEAD_DAYS ahead (not the full
    future window — see that constant), unconditionally,
    on every run — not gated by status_label or a one-time lock. Outside
    that window, a match is only fetched if it has NEVER had a
    match_details payload at all — this still catches historical/
    backfilled matches that need at least one pull, without perpetually
    re-hitting FIFA for settled history forever.

    This is the bounded, API-calling task: it only fetches and stores raw
    payloads — nothing is parsed into other tables here (the match page
    parses the latest stored payloads at request time). Re-fetching stays
    bounded to where it's actually likely to matter (recent activity)
    because a stale/incomplete snapshot (the real case that motivated
    this: a penalty shootout still in progress when fetched) can only be
    fixed by a FRESH fetch.
    """
    past_days, future_days = _get_window_days()
    today = date.today()
    window_start = today - timedelta(days=past_days)
    # Upper bound is the short detail lookahead, capped by the configured
    # future window, taken to END of that day (a bare date would compare
    # as midnight and exclude that day's own kickoffs).
    lookahead_days = min(future_days, DETAIL_LOOKAHEAD_DAYS)
    window_end = datetime.combine(today + timedelta(days=lookahead_days), datetime.max.time())

    # Both branches are capped at window_end: the "never fetched" branch
    # still sweeps up old/backfilled matches, but no longer drags in every
    # future fixture. Matches with NULL kickoff_at are skipped (they have
    # no details to fetch yet).
    pending = fetch_all(
        """
        SELECT id, fifa_competition_id, fifa_season_id, fifa_stage_id, fifa_match_id
        FROM soccer_matches
        WHERE kickoff_at <= %s
          AND (
               kickoff_at >= %s
               OR NOT EXISTS (
                   SELECT 1 FROM soccer_raw_payloads
                   WHERE endpoint = 'match_details' AND fifa_match_id = soccer_matches.fifa_match_id
               )
          )
        """,
        (window_end, window_start),
    )

    fetched = 0
    for match in pending:
        try:
            details = fetch_match_details(
                match["fifa_competition_id"], match["fifa_season_id"],
                match["fifa_stage_id"], match["fifa_match_id"],
            )
            _store_raw("match_details", match["fifa_competition_id"], match["fifa_match_id"], details)

            events = fetch_match_events(
                match["fifa_competition_id"], match["fifa_season_id"],
                match["fifa_stage_id"], match["fifa_match_id"],
            )
            _store_raw("match_events", match["fifa_competition_id"], match["fifa_match_id"], events)
            fetched += 1
        except Exception as exc:
            log.error("Detail/events fetch failed for match %s: %s", match["fifa_match_id"], exc)
            continue

    log.info(
        "Fetched details/events for %d/%d candidate matches (window: %s to %s)",
        fetched, len(pending), window_start, window_end,
    )


# ── TASK 3 — PRUNE RAW PAYLOAD HISTORY (local, free) ──────────────────────────

RAW_PAYLOAD_RETENTION_COUNT = 3
RAW_PAYLOAD_RETENTION_COUNT_MATCHES = 1


def prune_raw_payloads():
    """
    Prunes older snapshots from soccer_raw_payloads, keeping the most
    recent N rows per (endpoint, fifa_competition_id, fifa_match_id)
    group, where N depends on the endpoint:
      - endpoint = 'matches' (the per-competition calendar payloads):
        RAW_PAYLOAD_RETENTION_COUNT_MATCHES (1). These are large, can be
        rebuilt from FIFA on demand, and the normalized soccer_matches
        rows already hold everything parsed from them.
      - every other endpoint (match_details, match_events, ...):
        RAW_PAYLOAD_RETENTION_COUNT (3).

    ADDED 2026-09-18: this table was growing without bound — every
    refetch of a match added a new row instead of replacing the old one,
    and ingest_match_details() re-fetching every match inside the rolling
    window on each run makes that WORSE, not better, since those matches
    get refetched on every run instead of once ever.

    This PRUNES, it does not collapse to a single row per group for the
    per-match endpoints — losing all history would remove exactly what
    made two real issues diagnosable in practice (a match_events payload
    going from empty to populated across separate pulls; a goals
    discrepancy resolved by comparing snapshots over time).
    RAW_PAYLOAD_RETENTION_COUNT is deliberately small but not 1, as the
    balance between bounding growth and keeping that value. The
    'matches' calendar payloads are the exception (see above): nothing
    has needed their history.

    fifa_match_id is NULL for the "matches" (calendar page) endpoint —
    COALESCE'd to '' so those rows group correctly per competition
    instead of all colliding under one NULL bucket.
    """
    execute(
        """
        DELETE FROM soccer_raw_payloads
        WHERE id IN (
            SELECT id FROM (
                SELECT id, endpoint, ROW_NUMBER() OVER (
                    PARTITION BY endpoint, fifa_competition_id, COALESCE(fifa_match_id, '')
                    ORDER BY fetched_at DESC
                ) AS rn
                FROM soccer_raw_payloads
            ) ranked
            WHERE rn > CASE WHEN endpoint = 'matches' THEN %s ELSE %s END
        )
        """,
        (RAW_PAYLOAD_RETENTION_COUNT_MATCHES, RAW_PAYLOAD_RETENTION_COUNT),
    )
    log.info(
        "Pruned soccer_raw_payloads to the %d most recent snapshot(s) per competition for 'matches' "
        "and the %d most recent per (endpoint, competition, match) for every other endpoint",
        RAW_PAYLOAD_RETENTION_COUNT_MATCHES, RAW_PAYLOAD_RETENTION_COUNT,
    )


# ── DAG DEFINITION ─────────────────────────────────────────────────────────────

default_args = {
    "owner": "life_os",
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id=DAG_ID,
    default_args=default_args,
    description="Daily FIFA fixtures/results ingest for watched competitions",
    schedule_interval="@daily",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["soccer", "ingest"],
) as dag:

    fixtures_task = PythonOperator(
        task_id="ingest_fixtures",
        python_callable=ingest_fixtures,
    )

    details_task = PythonOperator(
        task_id="ingest_match_details",
        python_callable=ingest_match_details,
    )

    prune_task = PythonOperator(
        task_id="prune_raw_payloads",
        python_callable=prune_raw_payloads,
    )

    fixtures_task >> details_task >> prune_task

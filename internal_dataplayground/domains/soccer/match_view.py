# domains/soccer/match_view.py
"""
domains/soccer/match_view.py

Shadow render path for the soccer match-detail page (S2 of the soccer
raw-first migration). Reached only via /soccer/match/{id}?src=raw — the
default page still reads the normalized child tables and the derived
soccer_matches columns. Until S3 makes this the default, the two paths
exist side by side so their HTML can be compared page for page.

Everything the page needs is rebuilt here from the stored raw payloads in
soccer_raw_payloads (the latest match_details and match_events rows),
using the same parsers the daily DAG's parse task uses
(airflow/agents/soccer_agents.py::parse_match_lineup_data() and
parse_match_event_stats()). Importing those DAG-safe, DB-free agent
modules from FastAPI-side code has precedent (soccer_settings.py).

INDEPENDENCE RULE. This module must not import or query the five
normalized child-table models (lineups, goals, bookings, substitutions,
coaches), and must not read any soccer_matches column that S4 will
drop (formations, possession, attendance, penalty scores, team picture
URLs, shots/corners/fouls/offsides, details_fetched_at). From the match
row it reads only the identity, name, score, kickoff, status and venue
columns listed in build_context(). That independence is the whole point
of the shadow path: it proves the page can be served from raw alone
before anything is dropped.

PARITY RULES (what makes ?src=raw render byte-identical HTML to the
default path, given the same raw payloads):
  - Same parsers, same field names, same column types: Integer columns
    go through _as_int(), Float columns through _as_float().
  - Parser list order is kept for lineups, bookings and coaches; goals
    and substitutions are sorted by minute_numeric (stable, None first),
    which is what ORDER BY minute_numeric does in MariaDB.
  - A match with no match_details payload, or whose details fail to
    parse, renders with every derived field None and no child rows —
    the same thing the default path shows for a match the parse task has
    never populated. Event stats stay None unless a match_events payload
    exists (an empty list IS a payload and yields zeros, as in the DAG).
"""
import logging
import struct
from types import SimpleNamespace

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from domains.soccer.models import SoccerRawPayload
from domains.soccer.lineup_helpers import build_pitch_tokens, build_crest_url, build_fifa_match_url
from airflow.agents.payload_codec import decompress_json
from airflow.agents.soccer_agents import parse_match_lineup_data, parse_match_event_stats

log = logging.getLogger(__name__)

# Derived scalars that live as soccer_matches columns on the default path.
_DERIVED_SCALARS = (
    "home_formation", "away_formation",
    "possession_home", "possession_away", "attendance",
    "home_penalty_score", "away_penalty_score",
    "home_team_picture_url", "away_team_picture_url",
)
_STAT_KEYS = (
    "shots_home", "shots_away", "corners_home", "corners_away",
    "fouls_home", "fouls_away", "offsides_home", "offsides_away",
)


# ── LOADING ──────────────────────────────────────────────────────────────────

async def _load_latest_raw(db: AsyncSession, fifa_match_id: str, endpoint: str):
    """
    Latest decoded raw payload for one match + endpoint, or None.

    Filters by fifa_match_id only, exactly as the DAG's own readers do.
    Orders by fetched_at DESC, id DESC — the id tie-break is stricter than
    the DAG's fetched_at-only order (rows written in the same second would
    otherwise come back in unspecified order); it can only differ from the
    DAG in that tie case.

    Returns None when there is no row, when payload_gz is NULL, or when
    decoding raises (a warning is logged), mirroring the DAG's
    skip-and-log behaviour.
    """
    result = await db.execute(
        select(SoccerRawPayload.payload_gz)
        .where(
            SoccerRawPayload.endpoint == endpoint,
            SoccerRawPayload.fifa_match_id == fifa_match_id,
        )
        .order_by(SoccerRawPayload.fetched_at.desc(), SoccerRawPayload.id.desc())
        .limit(1)
    )
    row = result.first()
    if row is None:
        return None
    blob = row[0]
    if blob is None:
        log.warning("soccer raw %s for match %s has NULL payload_gz", endpoint, fifa_match_id)
        return None
    try:
        return decompress_json(blob)
    except Exception as exc:
        log.warning("Could not decode soccer raw %s for match %s: %s", endpoint, fifa_match_id, exc)
        return None


# ── TYPE COERCION (mirror the soccer_* column types) ─────────────────────────

def _as_int(value):
    """Integer-column value as the DB round trip would give it, else None."""
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_float(value):
    """
    Float-column value as the DB round trip would give it, else None.

    The soccer Float columns are MariaDB FLOAT (single precision), which
    returns six significant digits: a parsed 47.088547 comes back from the
    table as 47.0885. The template prints the raw value in the possession
    bar's style="width:...%", so this emulates that round trip (float32,
    then six significant digits) to keep the raw path's HTML identical.
    """
    if value is None:
        return None
    try:
        single = struct.unpack("f", struct.pack("f", float(value)))[0]
    except (TypeError, ValueError, OverflowError, struct.error):
        return None
    return float(f"{single:.6g}")


def _minute_key(row):
    """Sort key matching ORDER BY minute_numeric: NULLs first, stable."""
    return (row.minute_numeric is not None, row.minute_numeric or 0)


# ── CONTEXT BUILDING ─────────────────────────────────────────────────────────

def build_context(match, raw_details, raw_events) -> dict:
    """
    Pure function (no DB access): builds the template context for
    soccer_match_detail.html from a match row plus its raw payloads.

    From `match` only these attributes are read: id, competition_id,
    fifa_competition_id, fifa_season_id, fifa_stage_id, fifa_match_id,
    fifa_home_team_id, fifa_away_team_id, home_team_name, away_team_name,
    home_team_score, away_team_score, kickoff_at, fifa_match_status_code,
    status_label, venue_name.

    raw_details / raw_events are the decoded payloads, or None when
    missing.
    """
    view = SimpleNamespace(
        id=match.id,
        competition_id=match.competition_id,
        fifa_competition_id=match.fifa_competition_id,
        fifa_season_id=match.fifa_season_id,
        fifa_stage_id=match.fifa_stage_id,
        fifa_match_id=match.fifa_match_id,
        fifa_home_team_id=match.fifa_home_team_id,
        fifa_away_team_id=match.fifa_away_team_id,
        home_team_name=match.home_team_name,
        away_team_name=match.away_team_name,
        home_team_score=match.home_team_score,
        away_team_score=match.away_team_score,
        kickoff_at=match.kickoff_at,
        fifa_match_status_code=match.fifa_match_status_code,
        status_label=match.status_label,
        venue_name=match.venue_name,
    )
    for key in _DERIVED_SCALARS + _STAT_KEYS:
        setattr(view, key, None)

    parsed = None
    if raw_details is not None:
        try:
            parsed = parse_match_lineup_data(raw_details)
        except Exception as exc:
            log.warning("Failed to parse match_details for %s: %s", match.fifa_match_id, exc)

    lineups, goals, bookings, subs, coaches = [], [], [], [], []

    if parsed is not None:
        view.home_formation = parsed["home_formation"]
        view.away_formation = parsed["away_formation"]
        view.possession_home = _as_float(parsed["possession_home"])
        view.possession_away = _as_float(parsed["possession_away"])
        view.attendance = _as_int(parsed["attendance"])
        view.home_penalty_score = _as_int(parsed["home_penalty_score"])
        view.away_penalty_score = _as_int(parsed["away_penalty_score"])
        view.home_team_picture_url = parsed["home_team_picture_url"]
        view.away_team_picture_url = parsed["away_team_picture_url"]

        # Event stats are optional, as in the DAG: no events payload means
        # all eight stay None; a parse failure also leaves them None.
        if raw_events is not None:
            try:
                stats = parse_match_event_stats(
                    raw_events, match.fifa_home_team_id, match.fifa_away_team_id,
                )
                for key in _STAT_KEYS:
                    setattr(view, key, _as_int(stats[key]))
            except Exception as exc:
                log.warning("Failed to parse match_events for %s: %s", match.fifa_match_id, exc)
                for key in _STAT_KEYS:
                    setattr(view, key, None)

        lineups = [
            SimpleNamespace(
                team_side=r["team_side"],
                fifa_player_id=r["fifa_player_id"],
                shirt_number=_as_int(r["shirt_number"]),
                player_name=r["player_name"],
                position_code=_as_int(r["position_code"]),
                is_starter=bool(r["is_starter"]),
                is_captain=bool(r["is_captain"]),
                on_field_at_finish=bool(r["on_field_at_finish"]),
            )
            for r in parsed["lineups"]
        ]
        goals = sorted(
            (
                SimpleNamespace(
                    team_side=r["team_side"],
                    fifa_player_id=r["fifa_player_id"],
                    fifa_assist_player_id=r["fifa_assist_player_id"],
                    minute_display=r["minute_display"],
                    minute_numeric=_as_int(r["minute_numeric"]),
                )
                for r in parsed["goals"]
            ),
            key=_minute_key,
        )
        bookings = [
            SimpleNamespace(team_side=r["team_side"], fifa_player_id=r["fifa_player_id"])
            for r in parsed["bookings"]
        ]
        subs = sorted(
            (
                SimpleNamespace(
                    team_side=r["team_side"],
                    fifa_player_off_id=r["fifa_player_off_id"],
                    fifa_player_on_id=r["fifa_player_on_id"],
                    player_off_name=r["player_off_name"],
                    player_on_name=r["player_on_name"],
                    minute_display=r["minute_display"],
                    minute_numeric=_as_int(r["minute_numeric"]),
                )
                for r in parsed["substitutions"]
            ),
            key=_minute_key,
        )
        coaches = [
            SimpleNamespace(
                team_side=r["team_side"],
                name=r["name"],
                role_code=_as_int(r["role_code"]),
            )
            for r in parsed["coaches"]
        ]

    home_lineup = [l for l in lineups if l.team_side == "home"]
    away_lineup = [l for l in lineups if l.team_side == "away"]
    home_goals = [g for g in goals if g.team_side == "home"]
    away_goals = [g for g in goals if g.team_side == "away"]
    home_bookings = [b for b in bookings if b.team_side == "home"]
    away_bookings = [b for b in bookings if b.team_side == "away"]

    # TEMPORARY DUPLICATION: the scorer-line and head-coach logic below
    # copies what routers/soccer.py::soccer_match_detail does today on the
    # default path. S4 deletes the router copy, leaving this one.
    player_names = {l.fifa_player_id: l.player_name for l in lineups}

    def _scorer_lines(team_goals):
        return [
            {
                "name": player_names.get(g.fifa_player_id, "Unknown"),
                "minute": g.minute_display,
                "assist": player_names.get(g.fifa_assist_player_id) if g.fifa_assist_player_id else None,
            }
            for g in team_goals
        ]

    # role_code 0 = head coach (confirmed pattern; see the coach model's docstring).
    home_coach = next((c.name for c in coaches if c.team_side == "home" and c.role_code == 0), None)
    away_coach = next((c.name for c in coaches if c.team_side == "away" and c.role_code == 0), None)

    return {
        "match": view,
        "has_lineup_data": bool(lineups),
        "home_tokens": build_pitch_tokens(home_lineup, home_goals, home_bookings, view.home_formation),
        "away_tokens": build_pitch_tokens(away_lineup, away_goals, away_bookings, view.away_formation),
        "home_subs": [s for s in subs if s.team_side == "home"],
        "away_subs": [s for s in subs if s.team_side == "away"],
        "home_scorers": _scorer_lines(home_goals),
        "away_scorers": _scorer_lines(away_goals),
        "home_coach": home_coach,
        "away_coach": away_coach,
        "home_carded_ids": {b.fifa_player_id for b in home_bookings if b.fifa_player_id},
        "away_carded_ids": {b.fifa_player_id for b in away_bookings if b.fifa_player_id},
        "home_crest_url": build_crest_url(view.home_team_picture_url),
        "away_crest_url": build_crest_url(view.away_team_picture_url),
        "fifa_match_url": build_fifa_match_url(view),
    }


async def build_raw_match_context(db: AsyncSession, match) -> dict:
    """Loads the latest match_details / match_events and builds the page context."""
    raw_details = await _load_latest_raw(db, match.fifa_match_id, "match_details")
    raw_events = await _load_latest_raw(db, match.fifa_match_id, "match_events")
    return build_context(match, raw_details, raw_events)

# domains/nba/models.py
"""
NBA domain — ORM models (WO#33).

Schema shape: normalized relational tables, not a 1:1 port of the original
BigQuery nested-RECORD schema in nba_game_summary.py. MariaDB has no
equivalent of BigQuery's RECORD/REPEATED column types, so every
per-player-per-game statistics block from the source script becomes its
own flat table — one row per player per game — joined back to nba_games /
nba_teams / nba_players by foreign key. This was the one genuinely
hard-to-reverse call in this build and was confirmed with the project
owner before writing it (see WO#33's Step 1/Step 2 exchange).

v1 dedicated UI (domains/nba/routers/nba_games.py) covers Game,
BoxScoreTraditional, and PlayByPlayEvent. The nine other box-score variants
the source script described were dropped in N-A (migration
nb4_dr0pd34db0x001): their only source was stats.nba.com, which blocks us
and will not return, and they never held any rows.

Column sets are ported directly from each endpoint's `fields` skeleton in
nba_game_summary.py's VAR_NAMING_GUIDE — see that file for the original
field list each table below is normalizing out of a nested JSON blob.

Every table here is written to exclusively by the ingestion DAGs under
airflow/dags/nba/, via raw SQL (per CONTRIBUTING.md / GOVERNANCE.md §2.2 —
DAGs never import models.py). This file exists for the FastAPI routers to
query, and as the source of truth for the Alembic migration that creates
these tables.
"""
from sqlalchemy import (
    Boolean, Column, Date, Float, ForeignKey, Integer, String, Text,
    UniqueConstraint,
)
from sqlalchemy.orm import relationship

from core.base_model import Base


# ── Reference / dimension tables ────────────────────────────────────────────

class Team(Base):
    """
    Primarily the 30 real NBA franchises, seeded once via seed_data.py
    (run manually after migrating). The ingestion DAG is also allowed to
    write a placeholder row here — full_name only, tricode left NULL — for
    a team_id it's never seen before: preseason schedules occasionally
    include exhibition opponents (G League squads, international club
    teams) that were never one of the 30 and have no tricode/conference/
    division to speak of. Without this, a single exhibition game's foreign
    key would fail and abort that whole date's upsert (see the WO#33
    conversation history — this is exactly what happened backfilling
    October 2025's preseason slate). tricode is nullable specifically to
    allow this — NULL values don't count as duplicates under a UNIQUE
    index in MariaDB/InnoDB, so many placeholder rows can coexist without
    violating the constraint real franchises rely on to keep their
    tricodes unique.
    """
    __tablename__ = "nba_teams"

    id = Column(Integer, primary_key=True, autoincrement=False)  # NBA's own numeric team ID
    tricode = Column(String(3), nullable=True, unique=True)
    full_name = Column(String(60), nullable=False)
    conference = Column(String(10), nullable=True)   # "East" / "West"
    division = Column(String(20), nullable=True)

    @property
    def display_code(self) -> str:
        """What templates should show as the team's short label: the real
        tricode for the 30 franchises, or the placeholder's full_name
        ("Team #<id>") for an exhibition opponent with no tricode."""
        return self.tricode or self.full_name


class Player(Base):
    """
    Synced weekly from the PLAYERS endpoint (commonallplayers) by
    life_os_nba_player_sync.py — a full roster snapshot, not per-game data,
    so a weekly cadence is enough. Exists so the box score / play-by-play
    UI can show real names instead of bare person IDs.

    Full biographical detail (birthdate, college, draft info — the
    PLAYER_DETAIL endpoint in the original script) is deferred to the
    a later pass.
    """
    __tablename__ = "nba_players"

    person_id = Column(Integer, primary_key=True, autoincrement=False)  # NBA's own numeric player ID
    full_name = Column(String(120), nullable=False)
    team_id = Column(Integer, ForeignKey("nba_teams.id"), nullable=True)
    roster_status = Column(Integer, nullable=True)   # NBA's own convention: 1 = active, 0 = inactive
    from_year = Column(String(4), nullable=True)
    to_year = Column(String(4), nullable=True)


# ── Games ────────────────────────────────────────────────────────────────────

class Game(Base):
    """
    One row per game. Populated in two passes by the ingestion DAG:
      1. Discovery (GAME_DATA/gamecardfeed, by date) — game_id, game_date,
         game_status, game_status_text.
      2. Box-score summary (BS_SUMMARY) — fills in scores, team IDs, arena,
         attendance, and everything else, once the game has started.
    A row can legitimately exist with only discovery fields populated (a
    game later tonight that hasn't tipped off yet) — every non-key column
    is nullable for exactly this reason.
    """
    __tablename__ = "nba_games"

    game_id = Column(String(12), primary_key=True)    # NBA's own ID, e.g. "0022400231"
    season = Column(String(7), nullable=True)          # derived, e.g. "2024-25"
    game_date = Column(Date, nullable=False, index=True)

    game_status = Column(Integer, nullable=True)       # 1=scheduled, 2=live, 3=final
    game_status_text = Column(String(40), nullable=True)

    home_team_id = Column(Integer, ForeignKey("nba_teams.id"), nullable=True)
    away_team_id = Column(Integer, ForeignKey("nba_teams.id"), nullable=True)

    home_score = Column(Integer, nullable=True)
    away_score = Column(Integer, nullable=True)
    home_wins = Column(Integer, nullable=True)
    home_losses = Column(Integer, nullable=True)
    away_wins = Column(Integer, nullable=True)
    away_losses = Column(Integer, nullable=True)

    period = Column(Integer, nullable=True)            # final period reached (4, 5=OT1, ...)
    duration = Column(String(10), nullable=True)       # e.g. "2:15", as NBA returns it

    arena_name = Column(String(80), nullable=True)
    arena_city = Column(String(60), nullable=True)
    arena_state = Column(String(20), nullable=True)
    attendance = Column(Integer, nullable=True)

    game_label = Column(String(60), nullable=True)      # e.g. "Round 1" — playoffs only
    game_sub_label = Column(String(60), nullable=True)
    series_text = Column(String(60), nullable=True)

    home_team = relationship("Team", foreign_keys=[home_team_id])
    away_team = relationship("Team", foreign_keys=[away_team_id])


# ── Shared per-player-per-game mixin ─────────────────────────────────────────

class _PlayerGameStatMixin:
    """
    Shared identity columns for a "one row per player per game" box score
    table (gameId / teamId / personId / position). BoxScoreTraditional is
    the only table using it since N-A dropped the other nine variants.
    """
    id = Column(Integer, primary_key=True, autoincrement=True)
    # No index=True here: every table using this mixin declares a
    # UniqueConstraint("game_id", ...) with game_id as its leftmost
    # column, and InnoDB can already satisfy a game_id-only lookup from
    # that composite index's leftmost prefix — a separate single-column
    # index would just be redundant write overhead.
    game_id = Column(String(12), ForeignKey("nba_games.game_id"), nullable=False)
    team_id = Column(Integer, ForeignKey("nba_teams.id"), nullable=True)
    person_id = Column(Integer, ForeignKey("nba_players.person_id"), nullable=True)
    position = Column(String(10), nullable=True)


# ── V1 dedicated table: Traditional box score ───────────────────────────────

class BoxScoreTraditional(Base, _PlayerGameStatMixin):
    """
    The only box-score table (the nine stats.nba.com-only variants were
    dropped in N-A) — the "traditional" stat line most people mean by
    "box score," with a dedicated page. Source: the core-api gameDetails
    boxscore tab, via nba_agents.fetch_game_details_full().
    """
    __tablename__ = "nba_box_score_traditional"
    __table_args__ = (UniqueConstraint("game_id", "person_id", name="uq_bs_trad_game_player"),)

    minutes = Column(String(10), nullable=True)   # "34:12" — kept as NBA's own string format
    field_goals_made = Column(Integer, nullable=True)
    field_goals_attempted = Column(Integer, nullable=True)
    field_goal_percentage = Column(Float, nullable=True)
    three_pointers_made = Column(Integer, nullable=True)
    three_pointers_attempted = Column(Integer, nullable=True)
    three_pointer_percentage = Column(Float, nullable=True)
    free_throws_made = Column(Integer, nullable=True)
    free_throws_attempted = Column(Integer, nullable=True)
    free_throw_percentage = Column(Float, nullable=True)
    rebounds_offensive = Column(Integer, nullable=True)
    rebounds_defensive = Column(Integer, nullable=True)
    rebounds_total = Column(Integer, nullable=True)
    assists = Column(Integer, nullable=True)
    steals = Column(Integer, nullable=True)
    blocks = Column(Integer, nullable=True)
    turnovers = Column(Integer, nullable=True)
    fouls_personal = Column(Integer, nullable=True)
    points = Column(Integer, nullable=True)
    plus_minus = Column(Float, nullable=True)


# ── Play-by-play ─────────────────────────────────────────────────────────────

class PlayByPlayEvent(Base):
    """
    One row per action/event. Source: PBP (playbyplayv3). One of the three
    v1 dedicated-UI tables (see routers/nba_games.py's play-by-play tab).
    """
    __tablename__ = "nba_play_by_play"
    __table_args__ = (UniqueConstraint("game_id", "action_number", name="uq_pbp_game_action"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    # Same reasoning again: uq_pbp_game_action leads with game_id.
    game_id = Column(String(12), ForeignKey("nba_games.game_id"), nullable=False)
    action_number = Column(Integer, nullable=False)
    action_id = Column(Integer, nullable=True)

    period = Column(Integer, nullable=True)
    clock = Column(String(20), nullable=True)          # raw ISO-8601 duration, e.g. "PT11M32.00S"
    team_id = Column(Integer, ForeignKey("nba_teams.id"), nullable=True)
    team_tricode = Column(String(3), nullable=True)
    person_id = Column(Integer, ForeignKey("nba_players.person_id"), nullable=True)
    player_name = Column(String(80), nullable=True)

    action_type = Column(String(40), nullable=True)     # e.g. "shot", "rebound", "turnover"
    sub_type = Column(String(40), nullable=True)
    description = Column(Text, nullable=True)

    score_home = Column(Integer, nullable=True)
    score_away = Column(Integer, nullable=True)
    points_total = Column(Integer, nullable=True)

    shot_distance = Column(Integer, nullable=True)
    shot_result = Column(String(10), nullable=True)     # "Made" / "Missed"
    shot_value = Column(Integer, nullable=True)          # 2 or 3
    is_field_goal = Column(Boolean, nullable=True)
    location = Column(String(2), nullable=True)          # "h" / "v"
    shot_x = Column(Integer, nullable=True)               # xLegacy — shot-chart coordinate
    shot_y = Column(Integer, nullable=True)               # yLegacy — shot-chart coordinate

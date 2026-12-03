"""drop the nine empty nba_box_score_* tables (stats.nba.com-only, never populated)

Revision ID: nb4_dr0pd34db0x001
Revises: s0cc3r_r4wgz003
Create Date: 2026-11-30

⚠ down_revision assumes s0cc3r_r4wgz003 is your current single head. Before
applying this migration (run alembic inside the life_os_web container):
  1. Run `alembic heads`.
  2. If it prints exactly one hash and it's s0cc3r_r4wgz003, apply as-is.
  3. If it prints a different single hash, change down_revision below to
     that hash.
  4. If it prints more than one, run
       alembic merge heads -m "merge before nba drop empty box score tables"
     first, then point down_revision at that new merge revision instead.

Stage N-A of the NBA raw-first migration. Drops:

  nba_box_score_advanced, nba_box_score_misc, nba_box_score_scoring,
  nba_box_score_usage, nba_box_score_fourfactors, nba_box_score_tracking,
  nba_box_score_hustle, nba_box_score_defensive, nba_box_score_matchup

Why: each of these could only ever be filled from stats.nba.com, which blocks
us and is not expected back, so all nine are empty. The ingest DAG's
advanced-stats path and the ORM models for them are removed in the same
change. nba_box_score_traditional (fed by core-api.nba.com, with its own
page) is NOT touched.

upgrade():
  1. GUARD (online mode only): for each of the nine tables that exists,
     SELECT COUNT(*); if ANY has rows, raise RuntimeError naming every
     non-empty table and its count BEFORE anything is dropped. In offline
     (--sql) mode there is no connection, so the guard is skipped and the
     statements are emitted.
  2. DROP the nine tables.
  3. DELETE their rows from explorer_table_domains (created, and these rows
     seeded, by the ancestor migration expl0r3r_d0ma1ns001).

downgrade() recreates the nine tables EMPTY, with the same columns, column
order, nullability, foreign keys and unique-constraint names as
nb4_d0ma1n001 created them (duplicated here; migrations do not import each
other). It does NOT restore their explorer_table_domains rows — reassign
the tables on /explorer/settings if needed.
"""
from typing import Sequence, Union

from alembic import context, op
import sqlalchemy as sa

revision: str = 'nb4_dr0pd34db0x001'
down_revision: Union[str, None] = 's0cc3r_r4wgz003'  # ← verify per the note above
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# The eight "one row per player per game" tables, in nb4_d0ma1n001's
# creation order (traditional excluded — it is kept).
_PLAYER_STAT_TABLES = [
    ('nba_box_score_advanced', 'uq_bs_adv_game_player'),
    ('nba_box_score_misc', 'uq_bs_misc_game_player'),
    ('nba_box_score_scoring', 'uq_bs_score_game_player'),
    ('nba_box_score_usage', 'uq_bs_usage_game_player'),
    ('nba_box_score_fourfactors', 'uq_bs_four_game_player'),
    ('nba_box_score_tracking', 'uq_bs_track_game_player'),
    ('nba_box_score_hustle', 'uq_bs_hustle_game_player'),
    ('nba_box_score_defensive', 'uq_bs_def_game_player'),
]
_MATCHUP_TABLE = 'nba_box_score_matchup'
_ALL_NINE = [name for name, _ in _PLAYER_STAT_TABLES] + [_MATCHUP_TABLE]

# Drop order: matchup first, then the eight in reverse creation order.
_DROP_ORDER = [_MATCHUP_TABLE] + [name for name, _ in reversed(_PLAYER_STAT_TABLES)]

# Statistics columns per "one row per player per game" table, duplicated from
# nb4_d0ma1n001's _PLAYER_STAT_COLUMNS (identity columns are added by
# _create_player_stat_table below).
_PLAYER_STAT_COLUMNS: dict[str, list[tuple[str, "sa.types.TypeEngine"]]] = {
    'nba_box_score_advanced': [
        ('minutes', sa.String(10)), ('estimated_offensive_rating', sa.Float()),
        ('offensive_rating', sa.Float()), ('estimated_defensive_rating', sa.Float()),
        ('defensive_rating', sa.Float()), ('estimated_net_rating', sa.Float()),
        ('net_rating', sa.Float()), ('assist_percentage', sa.Float()),
        ('assist_to_turnover', sa.Float()), ('assist_ratio', sa.Float()),
        ('offensive_rebound_percentage', sa.Float()), ('defensive_rebound_percentage', sa.Float()),
        ('rebound_percentage', sa.Float()), ('turnover_ratio', sa.Float()),
        ('effective_field_goal_percentage', sa.Float()), ('true_shooting_percentage', sa.Float()),
        ('usage_percentage', sa.Float()), ('estimated_usage_percentage', sa.Float()),
        ('estimated_pace', sa.Float()), ('pace', sa.Float()), ('pace_per_40', sa.Float()),
        ('possessions', sa.Float()), ('pie', sa.Float()),
    ],
    'nba_box_score_misc': [
        ('minutes', sa.String(10)), ('points_off_turnovers', sa.Integer()),
        ('points_second_chance', sa.Integer()), ('points_fast_break', sa.Integer()),
        ('points_paint', sa.Integer()), ('opp_points_off_turnovers', sa.Integer()),
        ('opp_points_second_chance', sa.Integer()), ('opp_points_fast_break', sa.Integer()),
        ('opp_points_paint', sa.Integer()), ('blocks', sa.Integer()), ('blocks_against', sa.Integer()),
        ('fouls_personal', sa.Integer()), ('fouls_drawn', sa.Integer()),
    ],
    'nba_box_score_scoring': [
        ('minutes', sa.String(10)), ('pct_field_goals_attempted_2pt', sa.Float()),
        ('pct_field_goals_attempted_3pt', sa.Float()), ('pct_points_2pt', sa.Float()),
        ('pct_points_midrange_2pt', sa.Float()), ('pct_points_3pt', sa.Float()),
        ('pct_points_fast_break', sa.Float()), ('pct_points_free_throw', sa.Float()),
        ('pct_points_off_turnovers', sa.Float()), ('pct_points_paint', sa.Float()),
        ('pct_assisted_2pt', sa.Float()), ('pct_unassisted_2pt', sa.Float()),
        ('pct_assisted_3pt', sa.Float()), ('pct_unassisted_3pt', sa.Float()),
        ('pct_assisted_fgm', sa.Float()), ('pct_unassisted_fgm', sa.Float()),
    ],
    'nba_box_score_usage': [
        ('minutes', sa.String(10)), ('usage_percentage', sa.Float()),
        ('pct_field_goals_made', sa.Float()), ('pct_field_goals_attempted', sa.Float()),
        ('pct_three_pointers_made', sa.Float()), ('pct_three_pointers_attempted', sa.Float()),
        ('pct_free_throws_made', sa.Float()), ('pct_free_throws_attempted', sa.Float()),
        ('pct_rebounds_offensive', sa.Float()), ('pct_rebounds_defensive', sa.Float()),
        ('pct_rebounds_total', sa.Float()), ('pct_assists', sa.Float()), ('pct_turnovers', sa.Float()),
        ('pct_steals', sa.Float()), ('pct_blocks', sa.Float()), ('pct_blocks_allowed', sa.Float()),
        ('pct_personal_fouls', sa.Float()), ('pct_personal_fouls_drawn', sa.Float()),
        ('pct_points', sa.Float()),
    ],
    'nba_box_score_fourfactors': [
        ('minutes', sa.String(10)), ('effective_field_goal_percentage', sa.Float()),
        ('free_throw_attempt_rate', sa.Float()), ('team_turnover_percentage', sa.Float()),
        ('offensive_rebound_percentage', sa.Float()), ('opp_effective_field_goal_percentage', sa.Float()),
        ('opp_free_throw_attempt_rate', sa.Float()), ('opp_team_turnover_percentage', sa.Float()),
        ('opp_offensive_rebound_percentage', sa.Float()),
    ],
    'nba_box_score_tracking': [
        ('minutes', sa.String(10)), ('distance', sa.Float()),
        ('rebound_chances_offensive', sa.Integer()), ('rebound_chances_defensive', sa.Integer()),
        ('rebound_chances_total', sa.Integer()), ('touches', sa.Integer()),
        ('secondary_assists', sa.Integer()), ('free_throw_assists', sa.Integer()),
        ('passes', sa.Integer()), ('assists', sa.Integer()),
        ('contested_field_goals_made', sa.Integer()), ('contested_field_goals_attempted', sa.Integer()),
        ('contested_field_goal_percentage', sa.Float()), ('uncontested_field_goals_made', sa.Integer()),
        ('uncontested_field_goals_attempted', sa.Integer()), ('uncontested_field_goal_percentage', sa.Float()),
        ('field_goal_percentage', sa.Float()), ('defended_at_rim_field_goals_made', sa.Integer()),
        ('defended_at_rim_field_goals_attempted', sa.Integer()),
        ('defended_at_rim_field_goal_percentage', sa.Float()),
    ],
    'nba_box_score_hustle': [
        ('minutes', sa.String(10)), ('points', sa.Integer()), ('contested_shots', sa.Integer()),
        ('contested_shots_2pt', sa.Integer()), ('contested_shots_3pt', sa.Integer()),
        ('deflections', sa.Integer()), ('charges_drawn', sa.Integer()),
        ('screen_assists', sa.Integer()), ('screen_assist_points', sa.Integer()),
        ('loose_balls_recovered_offensive', sa.Integer()), ('loose_balls_recovered_defensive', sa.Integer()),
        ('loose_balls_recovered_total', sa.Integer()), ('offensive_box_outs', sa.Integer()),
        ('defensive_box_outs', sa.Integer()), ('box_out_player_team_rebounds', sa.Integer()),
        ('box_out_player_rebounds', sa.Integer()), ('box_outs', sa.Integer()),
    ],
    'nba_box_score_defensive': [
        ('matchup_minutes', sa.String(10)), ('partial_possessions', sa.Float()),
        ('switches_on', sa.Integer()), ('player_points', sa.Integer()),
        ('defensive_rebounds', sa.Integer()), ('matchup_assists', sa.Integer()),
        ('matchup_turnovers', sa.Integer()), ('steals', sa.Integer()), ('blocks', sa.Integer()),
        ('matchup_field_goals_made', sa.Integer()), ('matchup_field_goals_attempted', sa.Integer()),
        ('matchup_field_goal_percentage', sa.Float()), ('matchup_three_pointers_made', sa.Integer()),
        ('matchup_three_pointers_attempted', sa.Integer()), ('matchup_three_pointer_percentage', sa.Float()),
    ],
}


def _create_player_stat_table(table_name: str, unique_name: str) -> None:
    op.create_table(
        table_name,
        sa.Column('id', sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column('game_id', sa.String(12), sa.ForeignKey('nba_games.game_id'), nullable=False),
        sa.Column('team_id', sa.Integer(), sa.ForeignKey('nba_teams.id'), nullable=True),
        sa.Column('person_id', sa.Integer(), sa.ForeignKey('nba_players.person_id'), nullable=True),
        sa.Column('position', sa.String(10), nullable=True),
        *[sa.Column(name, col_type, nullable=True) for name, col_type in _PLAYER_STAT_COLUMNS[table_name]],
    )
    op.create_unique_constraint(unique_name, table_name, ['game_id', 'person_id'])


def upgrade() -> None:
    # 1. GUARD — never drop a table that holds data. Nothing has been
    #    changed yet if this raises. Skipped in offline (--sql) mode, where
    #    there is no live connection to query.
    if not context.is_offline_mode():
        conn = op.get_bind()
        inspector = sa.inspect(conn)
        non_empty = []
        for table in _ALL_NINE:
            if not inspector.has_table(table):
                continue
            count = conn.execute(sa.text(f"SELECT COUNT(*) FROM {table}")).scalar()
            if count and count > 0:
                non_empty.append(f"{table}={count}")
        if non_empty:
            raise RuntimeError(
                "Refusing to drop nba box-score tables that contain rows: "
                + ", ".join(non_empty)
                + ". Nothing was changed."
            )

    # 2. Drop the nine tables.
    for table in _DROP_ORDER:
        op.drop_table(table)

    # 3. Remove their explorer mapping rows. Literal names, no bind
    #    parameters, so this also renders correctly in offline mode.
    op.execute(
        "DELETE FROM explorer_table_domains WHERE table_name IN ("
        "'nba_box_score_advanced', 'nba_box_score_misc', 'nba_box_score_scoring', "
        "'nba_box_score_usage', 'nba_box_score_fourfactors', 'nba_box_score_tracking', "
        "'nba_box_score_hustle', 'nba_box_score_defensive', 'nba_box_score_matchup')"
    )


def downgrade() -> None:
    # Recreates the nine tables EMPTY, in nb4_d0ma1n001's order. Does not
    # restore explorer_table_domains rows — see module docstring.
    for table_name, unique_name in _PLAYER_STAT_TABLES:
        _create_player_stat_table(table_name, unique_name)

    op.create_table(
        _MATCHUP_TABLE,
        sa.Column('id', sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column('game_id', sa.String(12), sa.ForeignKey('nba_games.game_id'), nullable=False),
        sa.Column('team_id', sa.Integer(), sa.ForeignKey('nba_teams.id'), nullable=True),
        sa.Column('defender_person_id', sa.Integer(), sa.ForeignKey('nba_players.person_id'), nullable=False),
        sa.Column('defender_position', sa.String(10), nullable=True),
        sa.Column('offensive_person_id', sa.Integer(), sa.ForeignKey('nba_players.person_id'), nullable=False),
        sa.Column('matchup_minutes', sa.String(10), nullable=True),
        sa.Column('matchup_minutes_sort', sa.Float(), nullable=True),
        sa.Column('partial_possessions', sa.Float(), nullable=True),
        sa.Column('pct_defender_total_time', sa.Float(), nullable=True),
        sa.Column('pct_offensive_total_time', sa.Float(), nullable=True),
        sa.Column('pct_total_time_both_on', sa.Float(), nullable=True),
        sa.Column('switches_on', sa.Integer(), nullable=True),
        sa.Column('player_points', sa.Integer(), nullable=True),
        sa.Column('team_points', sa.Integer(), nullable=True),
        sa.Column('matchup_assists', sa.Integer(), nullable=True),
        sa.Column('matchup_potential_assists', sa.Integer(), nullable=True),
        sa.Column('matchup_turnovers', sa.Integer(), nullable=True),
        sa.Column('matchup_blocks', sa.Integer(), nullable=True),
        sa.Column('matchup_field_goals_made', sa.Integer(), nullable=True),
        sa.Column('matchup_field_goals_attempted', sa.Integer(), nullable=True),
        sa.Column('matchup_field_goals_percentage', sa.Float(), nullable=True),
        sa.Column('matchup_three_pointers_made', sa.Integer(), nullable=True),
        sa.Column('matchup_three_pointers_attempted', sa.Integer(), nullable=True),
        sa.Column('matchup_three_pointers_percentage', sa.Float(), nullable=True),
        sa.Column('help_blocks', sa.Integer(), nullable=True),
        sa.Column('help_field_goals_made', sa.Integer(), nullable=True),
        sa.Column('help_field_goals_attempted', sa.Integer(), nullable=True),
        sa.Column('help_field_goals_percentage', sa.Float(), nullable=True),
        sa.Column('matchup_free_throws_made', sa.Integer(), nullable=True),
        sa.Column('matchup_free_throws_attempted', sa.Integer(), nullable=True),
        sa.Column('shooting_fouls', sa.Integer(), nullable=True),
    )
    op.create_unique_constraint(
        'uq_bs_matchup_game_pair',
        _MATCHUP_TABLE,
        ['game_id', 'defender_person_id', 'offensive_person_id'],
    )

-- Reference DDL generated from domains/nba/models.py (WO#33).
-- Convenience sanity-check only -- the Alembic migrations are the source of truth.

CREATE TABLE nba_teams (
	id INTEGER NOT NULL, 
	tricode VARCHAR(3), 
	full_name VARCHAR(60) NOT NULL, 
	conference VARCHAR(10), 
	division VARCHAR(20), 
	PRIMARY KEY (id), 
	UNIQUE (tricode)
);

CREATE TABLE nba_players (
	person_id INTEGER NOT NULL, 
	full_name VARCHAR(120) NOT NULL, 
	team_id INTEGER, 
	roster_status INTEGER, 
	from_year VARCHAR(4), 
	to_year VARCHAR(4), 
	PRIMARY KEY (person_id), 
	FOREIGN KEY(team_id) REFERENCES nba_teams (id)
);

CREATE TABLE nba_games (
	game_id VARCHAR(12) NOT NULL, 
	season VARCHAR(7), 
	game_date DATE NOT NULL, 
	game_status INTEGER, 
	game_status_text VARCHAR(40), 
	home_team_id INTEGER, 
	away_team_id INTEGER, 
	home_score INTEGER, 
	away_score INTEGER, 
	home_wins INTEGER, 
	home_losses INTEGER, 
	away_wins INTEGER, 
	away_losses INTEGER, 
	period INTEGER, 
	duration VARCHAR(10), 
	arena_name VARCHAR(80), 
	arena_city VARCHAR(60), 
	arena_state VARCHAR(20), 
	attendance INTEGER, 
	game_label VARCHAR(60), 
	game_sub_label VARCHAR(60), 
	series_text VARCHAR(60), 
	PRIMARY KEY (game_id), 
	FOREIGN KEY(home_team_id) REFERENCES nba_teams (id), 
	FOREIGN KEY(away_team_id) REFERENCES nba_teams (id)
);

CREATE TABLE nba_box_score_traditional (
	minutes VARCHAR(10), 
	field_goals_made INTEGER, 
	field_goals_attempted INTEGER, 
	field_goal_percentage FLOAT, 
	three_pointers_made INTEGER, 
	three_pointers_attempted INTEGER, 
	three_pointer_percentage FLOAT, 
	free_throws_made INTEGER, 
	free_throws_attempted INTEGER, 
	free_throw_percentage FLOAT, 
	rebounds_offensive INTEGER, 
	rebounds_defensive INTEGER, 
	rebounds_total INTEGER, 
	assists INTEGER, 
	steals INTEGER, 
	blocks INTEGER, 
	turnovers INTEGER, 
	fouls_personal INTEGER, 
	points INTEGER, 
	plus_minus FLOAT, 
	id INTEGER NOT NULL AUTO_INCREMENT, 
	game_id VARCHAR(12) NOT NULL, 
	team_id INTEGER, 
	person_id INTEGER, 
	position VARCHAR(10), 
	PRIMARY KEY (id), 
	CONSTRAINT uq_bs_trad_game_player UNIQUE (game_id, person_id), 
	FOREIGN KEY(game_id) REFERENCES nba_games (game_id), 
	FOREIGN KEY(team_id) REFERENCES nba_teams (id), 
	FOREIGN KEY(person_id) REFERENCES nba_players (person_id)
);

CREATE TABLE nba_play_by_play (
	id INTEGER NOT NULL AUTO_INCREMENT, 
	game_id VARCHAR(12) NOT NULL, 
	action_number INTEGER NOT NULL, 
	action_id INTEGER, 
	period INTEGER, 
	clock VARCHAR(20), 
	team_id INTEGER, 
	team_tricode VARCHAR(3), 
	person_id INTEGER, 
	player_name VARCHAR(80), 
	action_type VARCHAR(40), 
	sub_type VARCHAR(40), 
	description TEXT, 
	score_home INTEGER, 
	score_away INTEGER, 
	points_total INTEGER, 
	shot_distance INTEGER, 
	shot_result VARCHAR(10), 
	shot_value INTEGER, 
	is_field_goal BOOL, 
	location VARCHAR(2), 
	shot_x INTEGER, 
	shot_y INTEGER, 
	PRIMARY KEY (id), 
	CONSTRAINT uq_pbp_game_action UNIQUE (game_id, action_number), 
	FOREIGN KEY(game_id) REFERENCES nba_games (game_id), 
	FOREIGN KEY(team_id) REFERENCES nba_teams (id), 
	FOREIGN KEY(person_id) REFERENCES nba_players (person_id)
);


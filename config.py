"""Shared settings, so file names and folders are written down in ONE place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent          # the folder this file is in
RAW_DIR = ROOT / "data" / "raw"                 # your original CSVs (never edited)
PROCESSED_DIR = ROOT / "data" / "processed"     # cleaned and analysis-ready files
TABLE_DIR = ROOT / "outputs" / "tables"
FIGURE_DIR = ROOT / "outputs" / "figures"
REPORT_DIR = ROOT / "outputs" / "reports"

REGULAR_FILE = RAW_DIR / "regular_season_totals_2010_2024.csv"
PLAYOFF_FILE = RAW_DIR / "play_off_totals_2010_2024.csv"

FIRST_SEASON = 2010      # 2010 means the 2010-11 season
LAST_SEASON = 2023       # 2023 means the 2023-24 season

for folder in (PROCESSED_DIR, TABLE_DIR, FIGURE_DIR, REPORT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

# Box-score columns we keep. The *_RANK columns and AVAILABLE_FLAG are dropped:
# the files do not say what they mean and the research questions do not need them.
ID_COLUMNS = ["SEASON_YEAR", "TEAM_ID", "TEAM_ABBREVIATION", "TEAM_NAME",
              "GAME_ID", "GAME_DATE", "MATCHUP", "WL"]
STAT_COLUMNS = ["MIN", "FGM", "FGA", "FG_PCT", "FG3M", "FG3A", "FG3_PCT", "FTM",
                "FTA", "FT_PCT", "OREB", "DREB", "REB", "AST", "TOV", "STL",
                "BLK", "BLKA", "PF", "PFD", "PTS", "PLUS_MINUS"]

# ---- Settings for the statistics (added in the audit) ----
SEED = 20101026          # fixed random seed, so every bootstrap gives the same answer each run
N_BOOT = 2000            # number of bootstrap resamples behind each interval
FIRST_TEST_SEASON = 2015 # RQ3: first season we forecast FROM (2015-16 -> outcome 2016-17)

# Raw files present? If not, run_all.py starts from the cleaned copies already in data/processed.
RAW_AVAILABLE = REGULAR_FILE.exists() and PLAYOFF_FILE.exists()

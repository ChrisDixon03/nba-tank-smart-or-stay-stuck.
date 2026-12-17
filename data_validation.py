"""
STEP 1: Inspect the raw files and check their quality.
This script only READS and REPORTS. It never changes the data.
Output: outputs/reports/data_quality_report.txt
"""
import pandas as pd
import config as c


def describe_structure(df, name):
    """Size, column types and missing values."""
    missing = df.isna().sum()
    missing = missing[missing > 0]
    return [
        f"\n{'=' * 70}\n{name}\n{'=' * 70}",
        f"Rows: {len(df):,}   Columns: {df.shape[1]}",
        "One row = one team in one game.",
        f"Seasons: {df.SEASON_YEAR.min()} to {df.SEASON_YEAR.max()} "
        f"({df.SEASON_YEAR.nunique()} seasons)",
        f"Teams (TEAM_ID): {df.TEAM_ID.nunique()}   Team names: {df.TEAM_NAME.nunique()}",
        "\nColumn types:\n" + df.dtypes.to_string(),
        "\nMissing values:\n" + (missing.to_string() if len(missing) else "none"),
    ]


def check_duplicates(df):
    """Exact duplicate rows, and repeated (game, team) pairs."""
    key = ["GAME_ID", "TEAM_ID"]
    repeated = df[df.duplicated(key, keep=False)]
    lines = [f"\nExactly identical rows: {df.duplicated().sum()}",
             f"Extra rows repeating a GAME_ID + TEAM_ID: {df.duplicated(key).sum()}"]
    if len(repeated):
        stats = c.ID_COLUMNS + c.STAT_COLUMNS
        same = len(repeated[stats].drop_duplicates()) == repeated[key].drop_duplicates().shape[0]
        lines.append(f"  Seasons affected: {sorted(repeated.SEASON_YEAR.unique())}")
        lines.append(f"  Are the game statistics identical within each repeat? {same}")
    return lines


def check_consistency(df):
    """Basketball arithmetic that must be true if the data is correct."""
    u = df.drop_duplicates(["GAME_ID", "TEAM_ID"])
    checks = {
        "made field goals > attempts": (u.FGM > u.FGA).sum(),
        "made 3-pointers > attempts": (u.FG3M > u.FG3A).sum(),
        "made free throws > attempts": (u.FTM > u.FTA).sum(),
        "REB != OREB + DREB": (u.REB != u.OREB + u.DREB).sum(),
        "PTS != 2*FGM + FG3M + FTM": (u.PTS != 2 * u.FGM + u.FG3M + u.FTM).sum(),
        "W/L disagrees with PLUS_MINUS": (
            ((u.WL == "W") & (u.PLUS_MINUS <= 0)) | ((u.WL == "L") & (u.PLUS_MINUS >= 0))).sum(),
        "WL not 'W' or 'L'": (~u.WL.isin(["W", "L"])).sum(),
        "games without exactly 2 teams": (u.groupby("GAME_ID").size() != 2).sum(),
    }
    # Put each team next to its opponent in the same game
    pairs = u.merge(u, on="GAME_ID", suffixes=("", "_opp"))
    pairs = pairs[pairs.TEAM_ID != pairs.TEAM_ID_opp]
    checks["PLUS_MINUS != points - opponent points"] = (
        pairs.PLUS_MINUS != pairs.PTS - pairs.PTS_opp).sum()
    checks["both teams have the same result"] = (pairs.WL == pairs.WL_opp).sum()
    block_problems = pairs[pairs.BLK != pairs.BLKA_opp]
    checks["blocks != opponent's 'blocks against' (minor)"] = len(block_problems)

    lines = ["\nConsistency checks (number of problem rows):"]
    lines += [f"  {name}: {int(n)}" for name, n in checks.items()]
    if len(block_problems):
        lines.append("  Block mismatches (left unchanged; BLK is not used in the models):")
        lines.append(block_problems[["SEASON_YEAR", "GAME_DATE", "MATCHUP", "BLK",
                                     "BLKA_opp"]].to_string(index=False))
    return lines


def games_per_season(df):
    """How many games each team played in each season."""
    games = df.drop_duplicates(["GAME_ID", "TEAM_ID"]).groupby(["SEASON_YEAR", "TEAM_ID"]).size()
    table = games.groupby("SEASON_YEAR").agg(teams="count", fewest_games="min", most_games="max")
    return ["\nTeams and games per season:\n" + table.to_string()]


def check_name_changes(df):
    """Franchises that appear under more than one name or abbreviation."""
    names = df.groupby("TEAM_ID").TEAM_NAME.unique()
    changed = names[names.str.len() > 1]
    return ["\nTEAM_IDs with more than one name (we join on TEAM_ID, not name):"] + [
        f"  {team_id}: {', '.join(sorted(n))}" for team_id, n in changed.items()]


def main():
    report = ["NBA DATA QUALITY REPORT (raw files)"]
    for name, path in [("REGULAR SEASON", c.REGULAR_FILE), ("PLAYOFFS", c.PLAYOFF_FILE)]:
        if not path.exists():
            raise FileNotFoundError(f"Please copy {path.name} into {c.RAW_DIR}")
        df = pd.read_csv(path)
        for step in (lambda d: describe_structure(d, name), check_duplicates,
                     check_consistency, games_per_season, check_name_changes):
            report += step(df)
    text = "\n".join(report)
    (c.REPORT_DIR / "data_quality_report.txt").write_text(text, encoding="utf-8")
    print(f"Saved data quality report to {c.REPORT_DIR}")


if __name__ == "__main__":
    main()

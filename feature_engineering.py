"""
STEP 3: Turn game rows into one row per team per season, add the playoff
variable, and link each season to the NEXT season.
"""
import pandas as pd
import config as c

TOTALS = ["MIN", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB", "REB",
          "AST", "TOV", "STL", "BLK", "PF", "PTS", "PLUS_MINUS"]


def add_opponent_columns(games):
    """Give every team-game row its opponent's statistics (needed for defence)."""
    opp = games[["GAME_ID", "TEAM_ID"] + TOTALS]
    both = games.merge(opp, on="GAME_ID", suffixes=("", "_OPP"))
    both = both[both.TEAM_ID != both.TEAM_ID_OPP]
    assert len(both) == len(games), "opponent matching failed"
    return both


def aggregate_team_seasons(games):
    """Add up each team's season, then calculate rates from the season totals."""
    games = games.assign(WIN=(games.WL == "W").astype(int))
    sum_cols = TOTALS + [f"{s}_OPP" for s in TOTALS] + ["WIN"]
    group = games.groupby(["SEASON_START", "SEASON_YEAR", "TEAM_ID"])
    t = group[sum_cols].sum()
    t["games"] = group.size()
    t = t.reset_index()

    t["wins"] = t.WIN
    t["losses"] = t.games - t.wins
    # A PERCENTAGE, not a count, so 66-game and 82-game seasons are comparable
    t["win_pct"] = t.wins / t.games

    # Per-game averages (also fair across different season lengths)
    for s in ["PTS", "REB", "OREB", "DREB", "AST", "TOV", "STL", "BLK", "PF", "PLUS_MINUS"]:
        t[f"{s.lower()}_per_game"] = t[s] / t.games
    t["opp_pts_per_game"] = t.PTS_OPP / t.games

    # Shooting from SEASON TOTALS (better than averaging each game's percentage)
    t["fg_pct"] = t.FGM / t.FGA
    t["fg3_pct"] = t.FG3M / t.FG3A
    t["ft_pct"] = t.FTM / t.FTA
    t["fg3a_rate"] = t.FG3A / t.FGA

    # Dean Oliver's "Four Factors", for the team (off) and its opponents (def)
    for side, own, other in [("off", "", "_OPP"), ("def", "_OPP", "")]:
        fgm, fg3m, fga = t[f"FGM{own}"], t[f"FG3M{own}"], t[f"FGA{own}"]
        fta, tov, oreb = t[f"FTA{own}"], t[f"TOV{own}"], t[f"OREB{own}"]
        t[f"{side}_efg_pct"] = (fgm + 0.5 * fg3m) / fga          # shooting
        t[f"{side}_tov_pct"] = tov / (fga + 0.44 * fta + tov)     # turnovers
        t[f"{side}_oreb_pct"] = oreb / (oreb + t[f"DREB{other}"])  # offensive rebounding
        t[f"{side}_ft_rate"] = t[f"FTM{own}"] / fga               # made free throws per shot (Oliver, Basketball-Reference)
        t[f"{side}_fta_rate"] = fta / fga                         # attempts version (sensitivity check only)

    # Possessions are NOT in the data. This is a standard ESTIMATE (0.44 = assumption)
    poss = 0.5 * sum(t[f"FGA{s}"] + 0.44 * t[f"FTA{s}"] - t[f"OREB{s}"] + t[f"TOV{s}"]
                     for s in ["", "_OPP"])
    t["off_rating"] = 100 * t.PTS / poss        # points scored per 100 possessions
    t["def_rating"] = 100 * t.PTS_OPP / poss    # points allowed per 100 possessions
    t["net_rating"] = t.off_rating - t.def_rating

    # Flag shortened seasons: nobody reached 82 games
    t["shortened_season"] = (t.groupby("SEASON_START").games.transform("max") < 82).astype(int)

    raw_totals = [col for col in sum_cols if col in t.columns]
    return t.drop(columns=raw_totals)


def add_playoffs(seasons, playoffs):
    """A team made the playoffs if it appears in the playoff file that season."""
    po = (playoffs.assign(WIN=(playoffs.WL == "W").astype(int))
          .groupby(["SEASON_START", "TEAM_ID"])
          .agg(playoff_games=("GAME_ID", "size"), playoff_wins=("WIN", "sum"))
          .reset_index())
    out = seasons.merge(po, on=["SEASON_START", "TEAM_ID"], how="left", validate="one_to_one")
    out["made_playoffs"] = out.playoff_games.notna().astype(int)
    out[["playoff_games", "playoff_wins"]] = out[["playoff_games", "playoff_wins"]].fillna(0).astype(int)
    assert (out.groupby("SEASON_START").made_playoffs.sum() == 16).all(), "expected 16 teams"
    return out


def make_next_season_pairs(t):
    """One row = performance in season t plus playoff outcome in season t+1."""
    nxt = t[["TEAM_ID", "SEASON_START", "SEASON_YEAR", "made_playoffs", "shortened_season"]].copy()
    nxt["SEASON_START"] -= 1     # so next year's row lines up with this year's row
    nxt = nxt.rename(columns={"SEASON_YEAR": "next_season",
                              "made_playoffs": "next_made_playoffs",
                              "shortened_season": "next_shortened"})
    # 'inner' keeps only rows that HAVE a following season, so 2023-24 drops out
    return t.merge(nxt, on=["TEAM_ID", "SEASON_START"], how="inner", validate="one_to_one")


def main():
    reg = pd.read_csv(c.PROCESSED_DIR / "regular_season_clean.csv")
    po = pd.read_csv(c.PROCESSED_DIR / "playoffs_clean.csv")

    seasons = aggregate_team_seasons(add_opponent_columns(reg))
    seasons = add_playoffs(seasons, po)

    # Label each franchise with its most recent name (matching is done on TEAM_ID)
    latest = reg.sort_values("GAME_DATE").groupby("TEAM_ID").TEAM_NAME.last()
    seasons.insert(3, "franchise", seasons.TEAM_ID.map(latest))
    names = reg.groupby(["SEASON_START", "TEAM_ID"]).TEAM_NAME.first().rename("name_that_season")
    seasons = seasons.join(names, on=["SEASON_START", "TEAM_ID"])

    # Table of franchise identifiers: which names each TEAM_ID used, and when
    ids = (reg.groupby(["TEAM_ID", "TEAM_NAME"]).SEASON_YEAR.agg(first_season="min", last_season="max")
           .reset_index().sort_values(["TEAM_ID", "first_season"]))
    ids.to_csv(c.TABLE_DIR / "franchise_identifiers.csv", index=False)

    pairs = make_next_season_pairs(seasons)
    seasons.to_csv(c.PROCESSED_DIR / "team_season.csv", index=False)
    pairs.to_csv(c.PROCESSED_DIR / "next_season_analysis.csv", index=False)
    print(f"Team-seasons: {len(seasons)}   Season-to-next-season pairs: {len(pairs)}")


if __name__ == "__main__":
    main()

"""STEP 4: Descriptive statistics and charts."""
import matplotlib
matplotlib.use("Agg")            # save charts to files without opening windows
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import config as c

KEY = ["win_pct", "pts_per_game", "opp_pts_per_game", "net_rating", "off_efg_pct",
       "def_efg_pct", "off_tov_pct", "def_tov_pct", "off_oreb_pct", "def_oreb_pct",
       "off_ft_rate", "def_ft_rate", "fg3a_rate"]


def save(name):
    plt.tight_layout()
    plt.savefig(c.FIGURE_DIR / name, dpi=200)
    plt.close()


def main():
    t = pd.read_csv(c.PROCESSED_DIR / "team_season.csv")
    pairs = pd.read_csv(c.PROCESSED_DIR / "next_season_analysis.csv")
    sns.set_theme(style="whitegrid")

    # ---- Tables ----
    t[KEY].describe().T.to_csv(c.TABLE_DIR / "descriptives_overall.csv")
    t.groupby("made_playoffs")[KEY].agg(["mean", "std"]).T.to_csv(
        c.TABLE_DIR / "descriptives_by_playoffs.csv")
    t.groupby("SEASON_YEAR")[KEY].mean().to_csv(c.TABLE_DIR / "league_averages_by_season.csv")
    transitions = pd.crosstab(pairs.made_playoffs, pairs.next_made_playoffs)
    transitions.index = ["Missed this season", "Made this season"]
    transitions.columns = ["Missed next season", "Made next season"]
    transitions.to_csv(c.TABLE_DIR / "playoff_transitions.csv")

    # ---- Figures ----
    plt.figure(figsize=(6, 4.5))
    sns.boxplot(data=t, x="made_playoffs", y="win_pct")
    plt.xticks([0, 1], ["Missed", "Qualified"])
    plt.xlabel("Playoffs (same season)")
    plt.ylabel("Regular-season win proportion")
    save("01_win_pct_by_playoffs.png")

    plt.figure(figsize=(6, 4.5))
    sns.histplot(t.win_pct, bins=20)
    plt.xlabel("Regular-season win proportion")
    save("02_win_pct_distribution.png")

    plt.figure(figsize=(6, 4.5))
    sns.heatmap(transitions, annot=True, fmt="d", cmap="Blues", cbar=False)
    save("03_playoff_transitions.png")

    plt.figure(figsize=(8, 4.5))
    trend = t.groupby("SEASON_YEAR")[["fg3a_rate", "off_efg_pct"]].mean()
    trend.plot(ax=plt.gca(), marker="o")
    plt.xticks(range(len(trend)), trend.index, rotation=45)
    plt.title("League trends: why we compare teams WITHIN each season")
    save("04_league_trends.png")
    print("Saved descriptive tables and figures")


if __name__ == "__main__":
    main()

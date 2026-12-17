"""
RQ4 (exploratory): Do teams coming off a LOW-WIN season reach the playoffs within the
next few seasons more often than teams stuck in the MIDDLE (28-38 wins, missed playoffs)?

Important wording: these files cannot show INTENT, so a low-win season is not called
"tanking". Draft picks, trades and coaching are not in the data either.

Groups (wins scaled to 82 games so shortened seasons are comparable):
  low_win  : fewer than 25 wins per 82 games
  middling : 28 to 38 wins per 82 games AND missed the playoffs
Outcomes, each "at least once in the next K seasons" (main K = 5, as in the proposal):
  playoffs  : made the playoffs (a low bar: 16 of 30 teams qualify every year)
  contender : a season of 50 or more wins per 82 games (a stricter proxy for contention)
Only seasons with a full K-season follow-up inside the data are used.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import config as c
from stats_utils import franchise_resamples

MAIN = dict(low=25, mid_low=28, mid_high=38)
ALTERNATIVES = {"main (<25 vs 28-38)": MAIN,
                "stricter (<22 vs 30-38)": dict(low=22, mid_low=30, mid_high=38),
                "looser (<28 vs 28-41)": dict(low=28, mid_low=28, mid_high=41)}


def label(t, low, mid_low, mid_high):
    w82 = t.win_pct * 82
    group = np.where(w82 < low, "low_win",
                     np.where((w82 >= mid_low) & (w82 <= mid_high) & (t.made_playoffs == 0), "middling", None))
    return pd.Series(group, index=t.index)


OUTCOMES = {"playoffs": "po", "contender": "ct"}
CONTENDER_WINS = 50


def add_follow_up(t, k_max=5):
    """For each team-season: the franchise's result in season t+1, t+2, ... t+k_max."""
    idx = t.set_index(["TEAM_ID", "SEASON_START"])
    series = {"po": idx.made_playoffs, "ct": (idx.win_pct * 82 >= CONTENDER_WINS).astype(int)}
    out = t.copy()
    for prefix, s in series.items():
        for k in range(1, k_max + 1):
            out[f"{prefix}_t{k}"] = s.reindex(list(zip(t.TEAM_ID, t.SEASON_START + k))).to_numpy()
    return out


def cohort(t, k, thresholds, first_of_spell=False, outcome="playoffs"):
    """Team-seasons in either group with a full k-season follow-up."""
    d = t.assign(group=label(t, **thresholds))
    if first_of_spell:
        # Keep only the first season of a run in the same group, so one long slump
        # does not count several times with overlapping follow-up windows.
        d = d.sort_values(["TEAM_ID", "SEASON_START"])
        prev = d.groupby("TEAM_ID").group.shift(1)
        d = d[d.group.ne(prev)]
    d = d[d.group.notna() & (d.SEASON_START + k <= c.LAST_SEASON)].copy()
    p = OUTCOMES[outcome]
    d["qualified_within_k"] = d[[f"{p}_t{j}" for j in range(1, k + 1)]].max(axis=1).astype(int)
    return d.reset_index(drop=True)


def difference(d, w=None):
    """Share qualifying within k: low-win minus middling (optionally weighted by bootstrap counts)."""
    w = np.ones(len(d)) if w is None else w
    share = lambda g: np.sum(w * (d.group == g) * d.qualified_within_k) / np.sum(w * (d.group == g))
    return share("low_win"), share("middling")


def compare(d, label_):
    lo, mid = difference(d)
    boot = []
    for rows in franchise_resamples(d):
        w = np.bincount(rows, minlength=len(d))
        if (w * (d.group == "low_win")).sum() and (w * (d.group == "middling")).sum():
            a, b = difference(d, w)
            boot.append(a - b)
    ci = np.percentile(boot, [2.5, 97.5])
    n = d.group.value_counts()
    return [label_, int(n.get("low_win", 0)), int(n.get("middling", 0)),
            d[d.group == "low_win"].TEAM_ID.nunique(), d[d.group == "middling"].TEAM_ID.nunique(),
            lo, mid, lo - mid, ci[0], ci[1], len(boot)]


def cumulative(d, k=5):
    """Share that has reached each outcome at least once by each year after the season."""
    rows = []
    for outcome, p in OUTCOMES.items():
        for g, sub in d.groupby("group"):
            for j in range(1, k + 1):
                rows.append([outcome, g, j, len(sub), sub[[f"{p}_t{i}" for i in range(1, j + 1)]].max(axis=1).mean()])
    return pd.DataFrame(rows, columns=["outcome", "group", "years_after", "n", "share_reached_by_then"])


def figure(cum):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    titles = {"playoffs": "Made the playoffs", "contender": f"{CONTENDER_WINS}+ win season (per 82 games)"}
    for ax, (outcome, part) in zip(axes, cum.groupby("outcome", sort=False)):
        for g, sub in part.groupby("group"):
            ax.plot(sub.years_after, sub.share_reached_by_then, marker="o",
                    label=f"{g.replace('_', '-')} (n={sub.n.iloc[0]})")
        ax.set(xlabel="Seasons after the low-win or middling season", ylim=(0, 1), xticks=range(1, 6),
               title=titles[outcome])
        ax.legend()
    axes[0].set_ylabel("Share that has reached it at least once")
    fig.suptitle("RQ4: after a low-win season vs a middling season")
    fig.tight_layout()
    fig.savefig(c.FIGURE_DIR / "rq4_cumulative.png", dpi=200)
    plt.close(fig)


def main():
    t = add_follow_up(pd.read_csv(c.PROCESSED_DIR / "team_season.csv"))
    rows = []
    for outcome in OUTCOMES:
        for k in (5, 3):
            rows.append([outcome] + compare(cohort(t, k, MAIN, outcome=outcome), f"main (<25 vs 28-38), within {k} seasons"))
            rows.append([outcome] + compare(cohort(t, k, MAIN, first_of_spell=True, outcome=outcome),
                                            f"first season of each spell only, within {k} seasons"))
        for name, th in ALTERNATIVES.items():
            if th is not MAIN:
                rows.append([outcome] + compare(cohort(t, 5, th, outcome=outcome), f"{name}, within 5 seasons"))
    table = pd.DataFrame(rows, columns=["outcome", "specification", "n_low_win", "n_middling", "franchises_low_win",
                                        "franchises_middling", "share_low_win", "share_middling",
                                        "difference", "ci_low", "ci_high", "resamples"])
    table.to_csv(c.TABLE_DIR / "rq4_comparison.csv", index=False)

    main_cohort = cohort(t, 5, MAIN)
    main_cohort[["SEASON_YEAR", "TEAM_ID", "franchise", "win_pct", "group", "qualified_within_k"]
                ].to_csv(c.TABLE_DIR / "rq4_cohort.csv", index=False)
    cum = cumulative(main_cohort)
    cum.to_csv(c.TABLE_DIR / "rq4_cumulative.csv", index=False)
    figure(cum)
    print("RQ4 done")


if __name__ == "__main__":
    main()

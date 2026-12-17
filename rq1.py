"""
RQ1: How closely is regular-season performance linked to playoff qualification
in the SAME season?

Why this is not a simple t-test on 420 rows:
* Teams in the same season compete for the same 16 places, so they are not independent.
* The same franchise appears in every season, so its rows are related.
So every comparison below is made WITHIN a season, and the uncertainty allows for
repeated franchises (and, in one version, for seasons as well).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import config as c
from stats_utils import franchise_resamples


def season_table(t):
    """Each season on its own: averages, gap, concordance and record overlap."""
    rows = []
    for season, g in t.groupby("SEASON_YEAR"):
        yes, no = g[g.made_playoffs == 1].win_pct.to_numpy(), g[g.made_playoffs == 0].win_pct.to_numpy()
        # Concordance: of all (qualifier, non-qualifier) pairs, the share where the
        # qualifier had the better record. Ties count as half.
        cmp = np.sign(yes[:, None] - no[None, :])
        rows.append([season, len(g), yes.mean(), no.mean(), yes.mean() - no.mean(),
                     (cmp > 0).mean() + 0.5 * (cmp == 0).mean(),
                     int(no.max() > yes.min())])
    return pd.DataFrame(rows, columns=["season", "teams", "mean_qualified", "mean_missed",
                                       "difference", "concordance", "records_overlap"])


def gap_models(t, label):
    """
    The gap in win proportion between qualifiers and non-qualifiers, three ways.
    All include season fixed effects (C(SEASON_START)), so teams are only compared
    with teams from the same season.
    """
    formula = "win_pct ~ made_playoffs + C(SEASON_START)"
    # With 14 season dummies and only 14-30 clusters, the clustered variance of some
    # season DUMMIES is not well defined and statsmodels warns. Those dummies are not
    # reported; the made_playoffs standard error is unaffected.
    warnings.filterwarnings("ignore", message="invalid value encountered in sqrt")
    franchise = pd.factorize(t.TEAM_ID)[0]
    season = pd.factorize(t.SEASON_START)[0]
    fits = {
        "season effects, SEs clustered by franchise":
            smf.ols(formula, t).fit(cov_type="cluster", cov_kwds={"groups": franchise}, use_t=True),
        "season effects, SEs clustered by franchise and season":
            smf.ols(formula, t).fit(cov_type="cluster",
                                    cov_kwds={"groups": np.column_stack([franchise, season])}, use_t=True),
    }
    rows = []
    for name, m in fits.items():
        low, high = m.conf_int().loc["made_playoffs"]
        rows.append([label, name, int(m.nobs), m.params["made_playoffs"], low, high,
                     m.pvalues["made_playoffs"]])
    # Third version: no formula for the standard error at all. Redraw whole franchises
    # 2,000 times and re-estimate the within-season gap each time.
    boot = [within_season_gap(t, np.bincount(r, minlength=len(t))) for r in franchise_resamples(t)]
    low, high = np.percentile(boot, [2.5, 97.5])
    rows.append([label, "season effects, franchise bootstrap interval", len(t),
                 within_season_gap(t), low, high, np.nan])
    return rows


def within_season_gap(t, weights=None):
    """Same number as the season-effects regression, computed directly:
    remove each season's average, then compare qualifiers with non-qualifiers."""
    w = np.ones(len(t)) if weights is None else weights.astype(float)
    season = pd.factorize(t.SEASON_START)[0]
    def demean(v):
        means = np.bincount(season, w * v) / np.bincount(season, w)
        return v - means[season]
    x, y = demean(t.made_playoffs.to_numpy(float)), demean(t.win_pct.to_numpy(float))
    return (w * x * y).sum() / (w * x * x).sum()


def pooled_concordance(t, weights=None):
    """Concordance pooled over seasons, only comparing teams from the same season."""
    w = np.ones(len(t)) if weights is None else weights
    agree = total = 0.0
    for _, g in t.assign(w=w).groupby("SEASON_START"):
        yes, no = g[g.made_playoffs == 1], g[g.made_playoffs == 0]
        cmp = np.sign(yes.win_pct.to_numpy()[:, None] - no.win_pct.to_numpy()[None, :])
        score = (cmp > 0) + 0.5 * (cmp == 0)
        pair_w = yes.w.to_numpy()[:, None] * no.w.to_numpy()[None, :]
        agree += (score * pair_w).sum()
        total += pair_w.sum()
    return agree / total


def concordance_with_ci(t):
    """Franchise bootstrap: a franchise drawn twice counts twice (weights)."""
    t = t.reset_index(drop=True)
    boot = [pooled_concordance(t, np.bincount(rows, minlength=len(t)))
            for rows in franchise_resamples(t)]
    low, high = np.percentile(boot, [2.5, 97.5])
    return pd.DataFrame([[pooled_concordance(t), low, high, len(boot)]],
                        columns=["concordance", "ci_low", "ci_high", "resamples"])


def figure(s):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(s))
    ax.plot(x, s.mean_qualified, marker="o", label="Qualified")
    ax.plot(x, s.mean_missed, marker="o", label="Missed")
    ax.set_xticks(x, s.season, rotation=45)
    ax.set_ylabel("Mean regular-season win proportion")
    ax.set_title("RQ1: gap between qualifiers and non-qualifiers, season by season")
    ax.legend()
    fig.tight_layout()
    fig.savefig(c.FIGURE_DIR / "rq1_by_season.png", dpi=200)
    plt.close(fig)


def main():
    t = pd.read_csv(c.PROCESSED_DIR / "team_season.csv")
    s = season_table(t)
    full = t[t.shortened_season == 0].reset_index(drop=True)
    s.to_csv(c.TABLE_DIR / "rq1_by_season.csv", index=False)
    rows = gap_models(t, "all seasons") + gap_models(full, "full-length seasons only")
    pd.DataFrame(rows, columns=["sample", "specification", "n", "difference", "ci_low", "ci_high", "p_value"]
                 ).to_csv(c.TABLE_DIR / "rq1_models.csv", index=False)
    concordance_with_ci(t).to_csv(c.TABLE_DIR / "rq1_concordance.csv", index=False)
    figure(s)
    print("RQ1 done")


if __name__ == "__main__":
    main()

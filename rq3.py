"""
RQ3: Does this season's performance predict NEXT season's playoff qualification?

Leakage rule: to forecast the season after season t, the model may only learn from
pairs whose outcome was already known at the end of season t.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import accuracy_score, roc_auc_score, brier_score_loss, log_loss
import config as c
from stats_utils import franchise_resamples

BASE = "base_rate"             # same probability for everyone
STATUS = "current_status"      # uses only: did you make it this season?
RECORD = "win_pct_logistic"    # PRIMARY model
BOTH = "win_pct_and_status"
METHODS = [BASE, STATUS, RECORD, BOTH]
FEATURES = {RECORD: ["win_pct"], BOTH: ["win_pct", "made_playoffs"]}
METRICS = ["accuracy", "roc_auc", "brier", "log_loss"]


def design(data, cols):
    return sm.add_constant(data[cols], has_constant="add")


def out_of_time(d, first_test=c.FIRST_TEST_SEASON):
    """Train on the past, forecast one season, move forward a year, repeat."""
    results = []
    for season in sorted(d.SEASON_START.unique()):
        if season < first_test:
            continue
        train = d[d.SEASON_START < season]
        test = d[d.SEASON_START == season].copy()
        # Leakage guard: every training outcome happened by the season we forecast FROM
        assert (train.SEASON_START + 1).max() <= season
        test[BASE] = train.next_made_playoffs.mean()
        rates = train.groupby("made_playoffs").next_made_playoffs.mean()
        test[STATUS] = test.made_playoffs.map(rates)
        for name, cols in FEATURES.items():
            model = sm.Logit(train.next_made_playoffs, design(train, cols)).fit(disp=0)
            test[name] = model.predict(design(test, cols))
        results.append(test)
    return pd.concat(results, ignore_index=True)


def scores(y, p, ranks_teams=True):
    """ranks_teams=False for base_rate: it gives every team in a season the SAME
    probability, so it cannot rank teams and its AUC is 0.5 by definition. (Pooled over
    seasons its value drifts a little from year to year, which would otherwise create
    a meaningless AUC.)"""
    auc = roc_auc_score(y, p) if ranks_teams and len(np.unique(p)) > 1 else 0.5
    return [accuracy_score(y, p >= 0.5), auc, brier_score_loss(y, p), log_loss(y, p, labels=[0, 1])]


def score_table(r, label):
    return [[label, m, len(r)] + scores(r.next_made_playoffs, r[m], m != BASE) for m in METHODS]


def outcome_label(r, prefix):
    """Name a sample by the outcome seasons it actually forecasts (read from the data)."""
    return f"{prefix} (forecasts {r.next_season.min()} to {r.next_season.max()})"


def paired_differences(r):
    """
    Is the model really better? Compare the SAME forecasts, resampling whole
    franchises (and separately whole seasons) to get a 95% interval for the gap.
    For accuracy and AUC a positive gap favours the first method; for Brier and
    log loss a negative gap does.
    """
    rng = np.random.default_rng(c.SEED)
    season_rows = [np.flatnonzero(r.SEASON_START.to_numpy() == s) for s in r.SEASON_START.unique()]
    by_season = [np.concatenate([season_rows[i] for i in rng.integers(0, len(season_rows), len(season_rows))])
                 for _ in range(c.N_BOOT)]
    resamples = {"franchises": list(franchise_resamples(r)), "seasons": by_season}
    y = r.next_made_playoffs.to_numpy()
    rows = []
    for first, second in [(RECORD, STATUS), (BOTH, STATUS), (RECORD, BASE)]:
        a, b = r[first].to_numpy(), r[second].to_numpy()
        ra, rb = first != BASE, second != BASE
        observed = np.subtract(scores(y, a, ra), scores(y, b, rb))
        for unit, samples in resamples.items():
            boot = np.array([np.subtract(scores(y[i], a[i], ra), scores(y[i], b[i], rb)) for i in samples])
            low, high = np.percentile(boot, [2.5, 97.5], axis=0)
            rows += [[first, second, unit, metric, observed[k], low[k], high[k]]
                     for k, metric in enumerate(METRICS)]
    return pd.DataFrame(rows, columns=["method", "compared_with", "resampled", "metric",
                                       "difference", "ci_low", "ci_high"])


def calibration(r):
    """Do forecasts of 70% come true about 70% of the time?"""
    y, p = r.next_made_playoffs, r[RECORD].clip(1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p))
    groups = pd.factorize(r.TEAM_ID)[0]
    cluster = dict(cov_type="cluster", cov_kwds={"groups": groups})
    # slope: ideal 1.  intercept (with slope fixed at 1): ideal 0.
    slope = sm.GLM(y, sm.add_constant(logit.rename("logit")), family=sm.families.Binomial()).fit(**cluster)
    level = sm.GLM(y, np.ones((len(y), 1)), offset=logit, family=sm.families.Binomial()).fit(**cluster)
    summary = pd.DataFrame(
        [["slope", 1, slope.params["logit"], *slope.conf_int().loc["logit"]],
         ["intercept", 0, level.params.iloc[0], *level.conf_int().iloc[0]]],
        columns=["measure", "ideal", "estimate", "ci_low", "ci_high"])
    bins = pd.qcut(p, 5, labels=False)
    table = r.assign(bin=bins + 1).groupby("bin").agg(
        n=("next_made_playoffs", "size"), mean_forecast=(RECORD, "mean"),
        observed_share=("next_made_playoffs", "mean"))
    return summary, table


def association(d, label):
    """Fit on all pairs to DESCRIBE the relationship (this is not a test of prediction)."""
    rows = []
    for name, cols in FEATURES.items():
        for unit in ["franchise", "franchise and season"]:
            groups = pd.factorize(d.TEAM_ID)[0]
            if "season" in unit:
                groups = np.column_stack([groups, pd.factorize(d.SEASON_START)[0]])
            m = sm.Logit(d.next_made_playoffs, design(d, cols)).fit(
                disp=0, cov_type="cluster", cov_kwds={"groups": groups}, use_t=True)
            low, high = np.exp(m.conf_int().loc["win_pct"] * 0.10)
            rows.append([label, name, unit, len(d), np.exp(m.params["win_pct"] * 0.10),
                         low, high, m.pvalues["win_pct"]])
    return rows


def figures(d, r, bins):
    plt.figure(figsize=(5.5, 5))
    plt.plot([0, 1], [0, 1], "--", color="grey", label="Perfect")
    plt.plot(bins.mean_forecast, bins.observed_share, marker="o", label="Model (5 equal groups)")
    plt.xlabel("Forecast probability")
    plt.ylabel("Share that qualified")
    plt.legend()
    plt.tight_layout()
    plt.savefig(c.FIGURE_DIR / "rq3_calibration.png", dpi=200)
    plt.close()

    grid = pd.DataFrame({"win_pct": np.linspace(d.win_pct.min(), d.win_pct.max(), 100)})
    model = sm.Logit(d.next_made_playoffs, design(d, ["win_pct"])).fit(disp=0)
    plt.figure(figsize=(7, 4.5))
    plt.plot(grid.win_pct, model.predict(design(grid, ["win_pct"])))
    jitter = np.random.default_rng(c.SEED).uniform(-0.02, 0.02, len(d))
    plt.scatter(d.win_pct, d.next_made_playoffs + jitter, alpha=0.25, s=12)
    plt.xlabel("Win proportion, season t")
    plt.ylabel("Probability of playoffs, season t+1")
    plt.tight_layout()
    plt.savefig(c.FIGURE_DIR / "rq3_probability.png", dpi=200)
    plt.close()

    gap = r.groupby("next_season").apply(
        lambda g: brier_score_loss(g.next_made_playoffs, g[RECORD], labels=[0, 1])
        - brier_score_loss(g.next_made_playoffs, g[STATUS], labels=[0, 1]), include_groups=False)
    plt.figure(figsize=(7.5, 4))
    plt.bar(gap.index, gap.values)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.ylabel("Brier: model minus current status\n(below 0 = model better)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(c.FIGURE_DIR / "rq3_by_season.png", dpi=200)
    plt.close()


def main():
    d = pd.read_csv(c.PROCESSED_DIR / "next_season_analysis.csv")
    full = d[(d.shortened_season == 0) & (d.next_shortened == 0)]
    # The first play-in game was played in August 2020 (2019-20 restart; see AUDIT.md), so
    # "before play-in" means the OUTCOME season is 2018-19 or earlier.
    before_playin = d[d.SEASON_START + 1 < 2019]

    r = out_of_time(d)
    keep = ["SEASON_YEAR", "next_season", "TEAM_ID", "franchise", "win_pct", "made_playoffs",
            "next_made_playoffs"] + METHODS
    r[keep].to_csv(c.TABLE_DIR / "rq3_forecasts.csv", index=False)

    rows = score_table(r, outcome_label(r, "main"))
    for data, start, name in [(d, 2013, "earlier start"), (d, 2017, "later start"),
                              (full, 2014, "full-length pairs only"),
                              (before_playin, 2014, "before play-in era only")]:
        rr = out_of_time(data, start)
        rows += score_table(rr, outcome_label(rr, name))
    pd.DataFrame(rows, columns=["sample", "method", "n"] + METRICS
                 ).to_csv(c.TABLE_DIR / "rq3_scores.csv", index=False)

    per_season = [[s, m, len(g), accuracy_score(g.next_made_playoffs, g[m] >= 0.5),
                   np.mean((g[m] - g.next_made_playoffs) ** 2)]
                  for s, g in r.groupby("next_season") for m in METHODS]
    pd.DataFrame(per_season, columns=["season_forecast", "method", "n", "accuracy", "brier"]
                 ).to_csv(c.TABLE_DIR / "rq3_by_season.csv", index=False)

    paired_differences(r).to_csv(c.TABLE_DIR / "rq3_differences.csv", index=False)
    summary, bins = calibration(r)
    summary.to_csv(c.TABLE_DIR / "rq3_calibration.csv", index=False)
    bins.to_csv(c.TABLE_DIR / "rq3_calibration_bins.csv")

    rows = (association(d, "all pairs") + association(full, "full-length pairs only")
            + association(before_playin, "before play-in era only"))
    pd.DataFrame(rows, columns=["sample", "model", "clustered_by", "n", "odds_ratio_per_0.10",
                                "ci_low", "ci_high", "p_value"]
                 ).to_csv(c.TABLE_DIR / "rq3_association.csv", index=False)
    figures(d, r, bins)


if __name__ == "__main__":
    main()

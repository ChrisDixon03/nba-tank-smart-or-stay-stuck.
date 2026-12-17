"""
RQ2: Which indicators are most strongly associated with winning?

Outcome and predictors are z-scores WITHIN each season. A coefficient of 0.5 means:
a team one standard deviation higher on this factor (other seven held equal) tends
to be 0.5 standard deviations higher in win proportion. It does NOT mean "causes".
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy import stats
import config as c
from stats_utils import clustered_ols, franchise_resamples, within_season_z

FACTORS = ["off_efg_pct", "off_tov_pct", "off_oreb_pct", "off_ft_rate",
           "def_efg_pct", "def_tov_pct", "def_oreb_pct", "def_ft_rate"]


def prepare(t, factors=FACTORS):
    z = within_season_z(t, factors + ["win_pct"])
    return z.win_pct, sm.add_constant(z[factors])


def save(name):
    plt.tight_layout()
    plt.savefig(c.FIGURE_DIR / name, dpi=200)
    plt.close()


def coefficient_table(t, y, X):
    model = clustered_ols(y, X, t)
    both = clustered_ols(y, X, t, two_way=True)
    plain = sm.OLS(y, X).fit()
    table = pd.DataFrame(index=FACTORS)
    table["pearson_r"] = [X[f].corr(y) for f in FACTORS]
    table["beta"] = model.params[FACTORS]
    table["ci_low"], table["ci_high"] = model.conf_int().loc[FACTORS].values.T
    table["two_way_ci_low"], table["two_way_ci_high"] = both.conf_int().loc[FACTORS].values.T
    table["p_value"] = model.pvalues[FACTORS]
    table["VIF"] = [variance_inflation_factor(X.values, i) for i in range(1, X.shape[1])]
    # How much R-squared is lost if this one factor is removed?
    table["unique_r2"] = [plain.rsquared - sm.OLS(y, X.drop(columns=f)).fit().rsquared for f in FACTORS]

    # Would the ranking survive with a different mix of franchises?
    Xv, yv = X.to_numpy(), y.to_numpy()
    ranks = []
    for i in franchise_resamples(t):
        beta = np.linalg.lstsq(Xv[i], yv[i], rcond=None)[0][1:]
        ranks.append(stats.rankdata(-np.abs(beta)))
    ranks = np.array(ranks)
    table["share_ranked_1st"] = (ranks == 1).mean(axis=0)
    table["share_ranked_top2"] = (ranks <= 2).mean(axis=0)
    # 95% range of each factor's rank (by absolute coefficient) across resamples
    table["rank_low"], table["rank_high"] = np.percentile(ranks, [2.5, 97.5], axis=0)
    return table.sort_values("beta", key=abs, ascending=False), plain


def diagnostics(t, y, X, plain):
    """Check the assumptions behind the regression."""
    resid, fitted = plain.resid, plain.fittedvalues
    cooks = plain.get_influence().cooks_distance[0]
    # Straight-line assumption: do squared terms add anything?
    X2 = X.assign(**{f"{f}_sq": X[f] ** 2 for f in FACTORS})
    curved = clustered_ols(y, X2, t)
    restriction = np.eye(X2.shape[1])[X.shape[1]:]
    # Are a franchise's errors in consecutive seasons related?
    lagged = pd.DataFrame({"team": t.TEAM_ID, "season": t.SEASON_START, "e": resid})
    lagged = lagged.sort_values(["team", "season"])
    lagged["previous"] = lagged.groupby("team").e.shift(1)
    rows = [
        ("R-squared", plain.rsquared),
        ("Largest VIF", max(variance_inflation_factor(X.values, i) for i in range(1, X.shape[1]))),
        ("Breusch-Pagan p (unequal spread)", het_breuschpagan(resid, X)[1]),
        ("Shapiro-Wilk p (normal residuals)", stats.shapiro(resid).pvalue),
        ("Residual skew", stats.skew(resid)),
        ("Residual excess kurtosis", stats.kurtosis(resid)),
        ("Squared terms: joint p (curvature)", float(curved.f_test(restriction).pvalue)),
        ("Squared terms: extra R-squared", curved.rsquared - plain.rsquared),
        ("Same-franchise consecutive-season residual correlation", lagged.e.corr(lagged.previous)),
        ("Largest Cook's distance", cooks.max()),
        ("Rows with Cook's distance above 4/n", int((cooks > 4 / len(y)).sum())),
    ]

    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    ax[0].scatter(fitted, resid, s=10)
    ax[0].axhline(0, color="black", linewidth=0.8)
    ax[0].set(xlabel="Fitted value", ylabel="Residual", title="Spread and curvature")
    sm.qqplot(resid, line="s", ax=ax[1], markersize=3)
    ax[1].set_title("Normality")
    ax[2].stem(cooks, markerfmt=".")
    ax[2].axhline(4 / len(y), color="red", linestyle="--")
    ax[2].set(xlabel="Team-season row", title="Influence (Cook's distance)")
    save("rq2_diagnostics.png")

    fig = plt.figure(figsize=(10, 14))
    sm.graphics.plot_partregress_grid(plain, exog_idx=list(range(1, 9)), grid=(4, 2), fig=fig)
    save("rq2_partial_regression.png")
    return pd.DataFrame(rows, columns=["check", "value"]), cooks


def alternative_models(t, cooks):
    """Do the conclusions change if we make different reasonable choices?"""
    y, X = prepare(t)
    out = {"main": clustered_ols(y, X, t).params[FACTORS]}

    keep = cooks <= 4 / len(y)
    out["without_influential_rows"] = clustered_ols(y[keep], X[keep], t[keep]).params[FACTORS]

    full = t[t.shortened_season == 0]
    out["full_length_seasons"] = clustered_ols(*prepare(full), full).params[FACTORS]

    alt = [f.replace("ft_rate", "fta_rate") for f in FACTORS]
    out["attempts_based_ft_rate"] = clustered_ols(*prepare(t, alt), t).params[alt].set_axis(FACTORS)

    out["weighted_by_games"] = sm.WLS(y, X, weights=t.games).fit().params[FACTORS]

    # Franchise effects: compare each franchise only with ITSELF in other seasons
    dummies = pd.get_dummies(t.TEAM_ID, drop_first=True, dtype=float)
    out["franchise_effects"] = sm.OLS(y, pd.concat([X, dummies.rename(columns=str)], axis=1)
                                      ).fit().params[FACTORS]
    return pd.DataFrame(out)


def main():
    t = pd.read_csv(c.PROCESSED_DIR / "team_season.csv")
    y, X = prepare(t)
    table, plain = coefficient_table(t, y, X)
    table.to_csv(c.TABLE_DIR / "rq2_coefficients.csv", index_label="factor")
    X[FACTORS].corr().to_csv(c.TABLE_DIR / "rq2_factor_correlations.csv", index_label="factor")
    checks, cooks = diagnostics(t, y, X, plain)
    checks.to_csv(c.TABLE_DIR / "rq2_diagnostics.csv", index=False)
    alternative_models(t, cooks).to_csv(c.TABLE_DIR / "rq2_alternative_models.csv", index_label="factor")

    # Fit each season separately (only 30 teams each, so individual values are noisy)
    season_betas = pd.DataFrame(
        {s: sm.OLS(*prepare(g)).fit().params[FACTORS] for s, g in t.groupby("SEASON_YEAR")}).T
    season_betas.to_csv(c.TABLE_DIR / "rq2_season_by_season.csv", index_label="season")

    plot = table.iloc[::-1]
    plt.figure(figsize=(7.5, 4.5))
    plt.errorbar(plot.beta, plot.index, fmt="o",
                 xerr=[plot.beta - plot.ci_low, plot.ci_high - plot.beta], capsize=3)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Standardised coefficient with 95% confidence interval")
    save("rq2_coefficients.png")


if __name__ == "__main__":
    main()

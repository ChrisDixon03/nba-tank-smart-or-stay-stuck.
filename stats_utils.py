"""Statistical tools shared by all three research questions."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import config as c


def clustered_ols(y, X, data, two_way=False):
    """
    Ordinary regression with CLUSTERED standard errors.

    The same franchise appears up to 14 times, so its rows are related. Clustering
    keeps the coefficients the same but calculates the uncertainty allowing for that.
    two_way=True also allows teams within the same SEASON to be related.
    use_t=True uses the more cautious t-distribution (we only have 30 franchises).
    """
    groups = pd.factorize(data.TEAM_ID)[0]
    if two_way:
        groups = np.column_stack([groups, pd.factorize(data.SEASON_START)[0]])
    return sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": groups}, use_t=True)


def franchise_resamples(data, n=c.N_BOOT):
    """
    Cluster bootstrap: draw 30 franchises WITH replacement, keeping all of each
    franchise's seasons together. Repeating this shows how much a result could vary.
    Yields the row positions of each resample.
    """
    rng = np.random.default_rng(c.SEED)
    ids = data.TEAM_ID.to_numpy()
    rows = [np.flatnonzero(ids == team) for team in np.unique(ids)]
    for _ in range(n):
        yield np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])


def within_season_z(data, cols):
    """How many standard deviations above/below that season's average each team was."""
    return data.groupby("SEASON_START")[cols].transform(lambda s: (s - s.mean()) / s.std())

"""
Independent checks. Each one recomputes something a DIFFERENT way from the main code
and compares. Any failure stops run_all.py, so a broken result cannot reach the report.
Output: outputs/reports/verification.txt
"""
import numpy as np
import pandas as pd
import config as c
import rq3

results = []


def check(name, ok, detail=""):
    results.append(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    return ok


def main():
    reg = pd.read_csv(c.PROCESSED_DIR / "regular_season_clean.csv")
    po = pd.read_csv(c.PROCESSED_DIR / "playoffs_clean.csv")
    t = pd.read_csv(c.PROCESSED_DIR / "team_season.csv")
    d = pd.read_csv(c.PROCESSED_DIR / "next_season_analysis.csv")

    # ---- Data handling ----
    for name, df in [("regular season", reg), ("playoffs", po)]:
        check(f"{name}: no repeated GAME_ID + TEAM_ID after cleaning",
              not df.duplicated(["GAME_ID", "TEAM_ID"]).any())
        check(f"{name}: every game has exactly one winner and one loser",
              (df.groupby("GAME_ID").WL.apply(lambda s: sorted(s) == ["L", "W"])).all())
    check("30 franchises in every season", (t.groupby("SEASON_START").TEAM_ID.nunique() == 30).all())
    check("16 playoff qualifiers in every season", (t.groupby("SEASON_START").made_playoffs.sum() == 16).all())
    po_teams = set(map(tuple, po[["SEASON_START", "TEAM_ID"]].drop_duplicates().to_numpy()))
    reg_teams = set(map(tuple, t[["SEASON_START", "TEAM_ID"]].to_numpy()))
    check("every playoff team is found in that season's regular season (matched on TEAM_ID)",
          po_teams <= reg_teams)
    check("league wins equal league losses in every season",
          (t.groupby("SEASON_START").apply(lambda g: g.wins.sum() == g.losses.sum(), include_groups=False)).all())

    # ---- Season-to-next-season pairs ----
    check("2023-24 is never a predictor season", (d.SEASON_START < c.LAST_SEASON).all())
    expected = 30 * (t.SEASON_START.nunique() - 1)
    check("number of pairs = 30 franchises x (seasons - 1)", len(d) == expected, f"{len(d)} vs {expected}")
    nxt = d.SEASON_START.add(1).astype(str) + "-" + d.SEASON_START.add(2).astype(str).str[-2:]
    check("each pair links season t to season t+1", (nxt == d.next_season).all())
    lookup = t.set_index(["TEAM_ID", "SEASON_START"]).made_playoffs
    again = lookup.reindex(list(zip(d.TEAM_ID, d.SEASON_START + 1))).to_numpy()
    check("next_made_playoffs equals the same TEAM_ID's result one season later",
          (again == d.next_made_playoffs.to_numpy()).all())

    # ---- Four Factors recomputed directly from game rows for every team-season ----
    g = reg.merge(reg[["GAME_ID", "TEAM_ID", "DREB"]], on="GAME_ID", suffixes=("", "_o"))
    g = g[g.TEAM_ID != g.TEAM_ID_o]
    s = g.groupby(["SEASON_START", "TEAM_ID"]).sum(numeric_only=True)
    direct = pd.DataFrame({
        "off_efg_pct": (s.FGM + 0.5 * s.FG3M) / s.FGA,
        "off_tov_pct": s.TOV / (s.FGA + 0.44 * s.FTA + s.TOV),
        "off_oreb_pct": s.OREB / (s.OREB + s.DREB_o),
        "off_ft_rate": s.FTM / s.FGA,
        "win_pct": g.assign(w=g.WL.eq("W")).groupby(["SEASON_START", "TEAM_ID"]).w.mean(),
    })
    built = t.set_index(["SEASON_START", "TEAM_ID"])[direct.columns].loc[direct.index]
    gap = (built - direct).abs().to_numpy().max()
    check("Four Factors and win_pct match a direct recalculation", gap < 1e-12, f"largest gap {gap:.1e}")

    # ---- RQ2: coefficients recomputed with plain numpy ----
    import rq2
    z = t.groupby("SEASON_START")[rq2.FACTORS + ["win_pct"]].transform(lambda v: (v - v.mean()) / v.std())
    X = np.column_stack([np.ones(len(z)), z[rq2.FACTORS].to_numpy()])
    beta = dict(zip(rq2.FACTORS, np.linalg.lstsq(X, z.win_pct.to_numpy(), rcond=None)[0][1:]))
    table = pd.read_csv(c.TABLE_DIR / "rq2_coefficients.csv").set_index("factor").beta
    gap = max(abs(table[f] - beta[f]) for f in rq2.FACTORS)
    check("RQ2 coefficients match a numpy least-squares refit", gap < 1e-10, f"largest gap {gap:.1e}")

    # ---- RQ1: gap from the regression equals the season-by-season calculation ----
    import rq1
    main_gap = pd.read_csv(c.TABLE_DIR / "rq1_models.csv").difference.iloc[0]
    check("RQ1 gap equals a direct within-season calculation",
          abs(main_gap - rq1.within_season_gap(t)) < 1e-10)

    # ---- RQ3: leakage test ----
    rng = np.random.default_rng(c.SEED)
    base = rq3.out_of_time(d)
    leak_free = True
    for season in sorted(base.SEASON_START.unique()):
        scrambled = d.copy()
        future = scrambled.SEASON_START >= season        # outcomes NOT known when forecasting from `season`
        scrambled.loc[future, "next_made_playoffs"] = rng.integers(0, 2, future.sum())
        again = rq3.out_of_time(scrambled)
        a = base[base.SEASON_START == season][rq3.METHODS].to_numpy()
        b = again[again.SEASON_START == season][rq3.METHODS].to_numpy()
        leak_free &= np.allclose(a, b, rtol=0, atol=1e-12)
    check("RQ3: scrambling not-yet-known outcomes leaves every forecast unchanged (no leakage)", leak_free,
          f"{base.SEASON_START.nunique()} forecast seasons tested")

    # ---- RQ3: scores recomputed by hand from the saved forecasts ----
    f = pd.read_csv(c.TABLE_DIR / "rq3_forecasts.csv")
    sc = pd.read_csv(c.TABLE_DIR / "rq3_scores.csv")
    main = sc[sc["sample"].str.startswith("main")].set_index("method")
    ok = True
    for m in rq3.METHODS:
        y, p = f.next_made_playoffs.to_numpy(), f[m].clip(1e-15, 1 - 1e-15).to_numpy()
        ok &= abs(main.loc[m, "brier"] - np.mean((p - y) ** 2)) < 1e-12
        ok &= abs(main.loc[m, "accuracy"] - np.mean((p >= 0.5) == y)) < 1e-12
        ok &= abs(main.loc[m, "log_loss"] + np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))) < 1e-9
    check("RQ3 accuracy, Brier and log loss match a hand calculation from the saved forecasts", ok)

    # ---- RQ4: main shares recomputed with a plain loop over the cohort ----
    cohort = pd.read_csv(c.TABLE_DIR / "rq4_cohort.csv")
    po = t.set_index(["TEAM_ID", "SEASON_START"]).made_playoffs
    ok = True
    for _, r in cohort.iterrows():
        start = int(r.SEASON_YEAR[:4])
        ok &= int(max(po[(r.TEAM_ID, start + k)] for k in range(1, 6))) == r.qualified_within_k
        ok &= start + 5 <= c.LAST_SEASON
    comp = pd.read_csv(c.TABLE_DIR / "rq4_comparison.csv").iloc[0]
    share = cohort.groupby("group").qualified_within_k.mean()
    ok &= abs(comp.share_low_win - share["low_win"]) < 1e-12 and abs(comp.share_middling - share["middling"]) < 1e-12
    check("RQ4 five-season playoff outcomes and shares match a plain recount (full follow-up only)", ok,
          f"{len(cohort)} team-seasons")

    text = "\n".join(results)
    (c.REPORT_DIR / "verification.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    if any(r.startswith("[FAIL]") for r in results):
        raise SystemExit("Verification failed: see outputs/reports/verification.txt")


if __name__ == "__main__":
    main()

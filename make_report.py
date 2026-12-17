"""
Writes outputs/reports/RESULTS_REPORT.md.
EVERY number in the report is read from a CSV table made by the analysis code.
Nothing is typed in by hand, so the report cannot drift away from the results.
"""
import hashlib
import json
import platform
import numpy as np
import pandas as pd
import config as c

T = lambda name: pd.read_csv(c.TABLE_DIR / f"{name}.csv")


def p_text(p):
    if pd.isna(p):
        return "n/a (bootstrap)"
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def md(df, decimals=3):
    """Turn a table into a Markdown table."""
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].map(lambda v: f"{v:.{decimals}f}")
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in df.to_numpy()]
    return "\n".join(lines)


def excludes_zero(low, high):
    return "excludes zero" if low > 0 or high < 0 else "includes zero"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def data_section():
    t = pd.read_csv(c.PROCESSED_DIR / "team_season.csv")
    removed_files = [c.TABLE_DIR / f"removed_duplicates_{p.stem}.csv" for p in (c.REGULAR_FILE, c.PLAYOFF_FILE)]
    ids = T("franchise_identifiers")
    renamed = ids.groupby("TEAM_ID").filter(lambda g: len(g) > 1)
    games = t.groupby("SEASON_YEAR").games.agg(["min", "max"]).reset_index()
    short = games[games["max"] < 82]
    odd = games[(games["max"] == 82) & (games["min"] < 82)]
    lines = ["## 1. Data handling", "",
             f"* Team-seasons: {len(t)} ({t.TEAM_ID.nunique()} franchises x {t.SEASON_YEAR.nunique()} seasons). "
             f"Playoff qualifiers per season: {sorted(int(v) for v in t.groupby('SEASON_YEAR').made_playoffs.sum().unique())}.",
             duplicates_line(removed_files),
             "* Shortened seasons (nobody played 82 games), kept but flagged and re-analysed without: "
             + "; ".join(f"{r.SEASON_YEAR} ({r['min']}-{r['max']} games)" for _, r in short.iterrows()) + ".",
             "* Full-length seasons where some teams played fewer than 82 games: "
             + "; ".join(f"{r.SEASON_YEAR} ({r['min']}-{r['max']})" for _, r in odd.iterrows())
             + ". The files do not say why; these are kept.",
             f"* 2023-24: used as an OUTCOME season (next-season qualification for 2022-23 predictors) but "
             f"never as a predictor season, because the data end there. Pairs available: "
             f"{len(pd.read_csv(c.PROCESSED_DIR / 'next_season_analysis.csv'))}.",
             f"* Franchises are matched on `TEAM_ID`, never on name. IDs with more than one name:",
             "", md(renamed.rename(columns={"TEAM_NAME": "name"})), ""]
    return lines


def duplicates_line(files):
    if not all(f.exists() for f in files):
        return ("* Duplicate rows: THE RAW FILES WERE NOT IN `data/raw/` FOR THIS RUN, so the cleaning step was not "
                "re-run and the removed rows are not listed here. This run started from the cleaned copies in "
                "`data/processed/`. Put both raw CSVs in `data/raw/` and rerun `python run_all.py` to regenerate this line.")
    reg, po = (pd.read_csv(f) for f in files)
    seasons = sorted(set(reg.SEASON_YEAR) | set(po.SEASON_YEAR))
    return (f"* Duplicate rows removed: {len(reg)} regular season, {len(po)} playoffs (seasons: {seasons}). "
            "Removed rows are saved in `outputs/tables/`. The code stops if any removed row differed from the row "
            "it repeated in a statistic we use; the repeats differed only in rank columns, which are not used.")


def rq1_section():
    s, m, k = T("rq1_by_season"), T("rq1_models"), T("rq1_concordance").iloc[0]
    main = m[(m["sample"] == "all seasons")]
    first = main.iloc[0]
    lines = ["## 2. RQ1: regular-season performance and playoff qualification", "",
             "Qualification is decided by standings, so this describes how tight the link is. "
             "It is not a discovery and not a prediction.", "",
             "**Per season (each season analysed on its own):**", "",
             md(s[["season", "mean_qualified", "mean_missed", "difference", "concordance", "records_overlap"]]), "",
             f"* Qualifiers averaged {s.difference.mean():.3f} higher win proportion than non-qualifiers within the same "
             f"season (range {s.difference.min():.3f} to {s.difference.max():.3f}).",
             f"* In {int(s.records_overlap.sum())} of {len(s)} seasons at least one team that missed the playoffs had a "
             "better record than a team that qualified. The data have no conference information, so the files cannot show why.", "",
             "**Gap in win proportion (qualified minus missed), allowing for seasons and repeated franchises:**", "",
             md(m.assign(p_value=m.p_value.map(p_text))), "",
             f"* Main estimate: {first.difference:.3f} (95% CI {first.ci_low:.3f} to {first.ci_high:.3f}). The three "
             "specifications share the same estimate (it is the same within-season comparison) and differ only in how "
             f"the uncertainty is calculated: their 95% intervals run from {main.ci_low.min():.3f} at the lowest to "
             f"{main.ci_high.max():.3f} at the highest, so the conclusion does not depend on how repeated observations are handled.",
             f"* Clustering by season as well uses only {s.season.nunique()} seasons, which is few clusters; "
             "the franchise bootstrap needs no formula and gives a similar interval.",
             f"* Concordance (chance a qualifier has a better record than a non-qualifier in the same season): "
             f"{k.concordance:.3f} (95% CI {k.ci_low:.3f} to {k.ci_high:.3f}, resampling whole franchises).", ""]
    return lines


def rq2_section():
    b, d, a, s = T("rq2_coefficients"), T("rq2_diagnostics"), T("rq2_alternative_models"), T("rq2_season_by_season")
    dv = dict(zip(d.check, d.value))
    corr = T("rq2_factor_correlations").set_index("factor")
    first, second = b.iloc[0], b.iloc[1]
    flips = [f for f in a.factor if np.sign(a.loc[a.factor == f].drop(columns="factor").to_numpy()).std() > 0]
    seasons_positive = (s.drop(columns="season") > 0).sum()
    cook_max = dv["Largest Cook's distance"]
    cook_rows = int(dv["Rows with Cook's distance above 4/n"])
    lines = ["## 3. RQ2: indicators associated with winning", "",
             "Outcome and predictors are within-season z-scores. A coefficient is the number of standard deviations "
             "of win proportion associated with one standard deviation of a factor, holding the other seven fixed. "
             "These are associations, not causes. The factors are built from the same games that decide wins, "
             "so a high R-squared is partly mechanical.", "",
             md(b[["factor", "pearson_r", "beta", "ci_low", "ci_high", "two_way_ci_low", "two_way_ci_high",
                   "VIF", "unique_r2", "share_ranked_1st", "share_ranked_top2", "rank_low", "rank_high"]]), "",
             f"* Model R-squared {dv['R-squared']:.3f}. Largest VIF {dv['Largest VIF']:.2f}, so predictors overlap little.",
             f"* Why do offensive rebounding and forcing turnovers have weak simple correlations (r = {b.set_index('factor').pearson_r['off_oreb_pct']:.2f} "
             f"and {b.set_index('factor').pearson_r['def_tov_pct']:.2f}) but clear coefficients? Offensive rebounding is correlated with "
             f"own shooting efficiency at {corr.loc['off_oreb_pct', 'off_efg_pct']:.2f}, and forcing turnovers with opponents' shooting "
             f"efficiency at {corr.loc['def_tov_pct', 'def_efg_pct']:.2f}. The coefficient compares teams that are equal on the other factors.",
             f"* `{first.factor}` has the largest coefficient ({first.beta:.3f}); it ranks first in "
             f"{first.share_ranked_1st:.1%} of franchise-bootstrap resamples. `{second.factor}` ranks in the top two in "
             f"{second.share_ranked_top2:.1%}. The 95% range of each factor's bootstrap rank is in the table (rank_low to "
             "rank_high): factors whose ranges overlap cannot be ordered against each other.",
             f"* Every confidence interval, clustered by franchise or by franchise and season, "
             f"{'excludes zero' if ((b.ci_low > 0) | (b.ci_high < 0)).all() and ((b.two_way_ci_low > 0) | (b.two_way_ci_high < 0)).all() else 'is shown in the table above'}.",
             "", "**Diagnostics:**", "", md(d.assign(value=[str(int(v)) if k.startswith("Rows") else f"{v:.4f}" for k, v in zip(d.check, d.value)])), "",
             f"* Equal spread: Breusch-Pagan {p_text(dv['Breusch-Pagan p (unequal spread)'])}; "
             f"normal residuals: Shapiro-Wilk {p_text(dv['Shapiro-Wilk p (normal residuals)'])}.",
             f"* Straight-line assumption: squared terms are jointly {p_text(dv['Squared terms: joint p (curvature)'])} "
             f"but add only {dv['Squared terms: extra R-squared']:.4f} to R-squared, so any curvature is small.",
             f"* A franchise's residuals in consecutive seasons correlate at {dv['Same-franchise consecutive-season residual correlation']:.3f}, "
             "which is why standard errors are clustered by franchise instead of treating rows as independent.",
             f"* Largest Cook's distance {cook_max:.3f}; {cook_rows} rows exceed the 4/n rule of thumb. "
             "Removing them is one of the alternative models below.", "",
             "**Do the coefficients change under other reasonable choices?**", "", md(a), "",
             f"* Factors whose sign differs between any two alternatives: {flips if flips else 'none'}.",
             f"* Fitting each season separately (30 teams each, so noisy), the number of the {len(s)} seasons with a positive "
             "coefficient was:", "", md(seasons_positive.rename("seasons_positive").reset_index().rename(
                 columns={"index": "factor"})), ""]
    return lines


def rq3_section():
    sc, df, cal, bins = T("rq3_scores"), T("rq3_differences"), T("rq3_calibration"), T("rq3_calibration_bins")
    assoc = T("rq3_association")
    fc = T("rq3_forecasts")
    n_seasons = fc.next_season.nunique()
    n_train = c.FIRST_TEST_SEASON - c.FIRST_SEASON
    group_sizes = f"{bins.n.min()} to {bins.n.max()}"
    assoc_seasons = pd.read_csv(c.PROCESSED_DIR / "next_season_analysis.csv").SEASON_START.nunique()
    per = T("rq3_by_season").pivot(index="season_forecast", columns="method", values="brier")
    better = per[per.win_pct_logistic < per.current_status].index.tolist()
    worse = per[per.win_pct_logistic >= per.current_status].index.tolist()
    main = sc[sc["sample"].str.startswith("main")]
    pick = lambda who, unit, metric: df[(df.method == who) & (df.compared_with == "current_status")
                                        & (df.resampled == unit) & (df.metric == metric)].iloc[0]
    lines = ["## 4. RQ3: does this season predict next season's playoffs?", "",
             "**Design.** Each forecast uses only seasons whose outcomes were already known; the model is refitted every year "
             f"(expanding window). The first forecast is for {fc.next_season.min()} ({n_train} seasons of training pairs). `verify.py` proves that "
             "scrambling not-yet-known outcomes leaves the forecasts unchanged.", "",
             "Methods: `base_rate` (everyone gets the league average), `current_status` (probability depends only on "
             "whether the team qualified this season; the fair 'same as last season' baseline, expressed as probabilities), "
             "`win_pct_logistic` (primary), `win_pct_and_status`.", "",
             "**Out-of-time scores** (accuracy and AUC: higher is better; Brier and log loss: lower is better):", "",
             md(main.drop(columns="sample")), ""]
    for who, name in [("win_pct_logistic", "Primary model"), ("win_pct_and_status", "Model with status added")]:
        lines += [f"**{name} minus `current_status`** (95% intervals from resampling franchises, and separately whole seasons):", ""]
        sub = df[(df.method == who) & (df.compared_with == "current_status")]
        lines += [md(sub[["resampled", "metric", "difference", "ci_low", "ci_high"]]), ""]
    acc, brier, auc = (pick("win_pct_logistic", "franchises", m) for m in ["accuracy", "brier", "roc_auc"])
    accs = pick("win_pct_logistic", "seasons", "accuracy")
    lines += [f"* Primary model vs current status: accuracy difference {acc.difference:+.3f} "
              f"(franchise-resampled interval {acc.ci_low:+.3f} to {acc.ci_high:+.3f}, which {excludes_zero(acc.ci_low, acc.ci_high)}; "
              f"season-resampled {accs.ci_low:+.3f} to {accs.ci_high:+.3f}, which {excludes_zero(accs.ci_low, accs.ci_high)}).",
              f"* Brier difference {brier.difference:+.3f} ({brier.ci_low:+.3f} to {brier.ci_high:+.3f}, "
              f"{excludes_zero(brier.ci_low, brier.ci_high)}); AUC difference {auc.difference:+.3f} "
              f"({auc.ci_low:+.3f} to {auc.ci_high:+.3f}, {excludes_zero(auc.ci_low, auc.ci_high)}).",
              f"* On accuracy, the difference of {acc.difference:+.3f} is about {round(acc.difference * int(main.n.iloc[0]))} "
              f"more correct calls out of {int(main.n.iloc[0])}. The season-resampled interval rests on only {n_seasons} forecast seasons, so treat it as rough.",
              f"* Season by season (Brier score), the primary model beat `current_status` in {len(better)} of {len(per)} forecast seasons; "
              f"it did not in: {', '.join(worse) if worse else 'none'}. See `rq3_by_season.png`.",
              "* Accuracy uses a hard 0.5 cut-off and can only change in whole teams, so it is the noisiest measure; "
              "Brier score and log loss use the probabilities and are more informative.", ""]
    prim_b = main[main.method == "win_pct_logistic"].brier.iloc[0]
    both_b = main[main.method == "win_pct_and_status"].brier.iloc[0]
    lines += [f"* Adding current playoff status to win proportion gives Brier {both_b:.4f} against {prim_b:.4f} for win proportion alone, "
              f"so status adds {'nothing measurable' if both_b >= prim_b else 'a little'} once the record is known.", "",
              "**Calibration** (are forecast probabilities honest?). Slope ideal 1; intercept ideal 0:", "", md(cal, 3), "",
              md(bins, 3), "",
              f"* Calibration slope {cal.estimate[0]:.2f} (95% CI {cal.ci_low[0]:.2f} to {cal.ci_high[0]:.2f}) and intercept "
              f"{cal.estimate[1]:.2f} ({cal.ci_low[1]:.2f} to {cal.ci_high[1]:.2f}). With only {group_sizes} teams per group, the five-group "
              "table is only a rough guide.", "",
              "**Sensitivity of the scores to sample choices:**", "", md(sc[sc.method.isin(["current_status", "win_pct_logistic"])]), "",
              "**Association using all pairs (odds ratio for +0.10 win proportion):**", "",
              md(assoc.assign(p_value=assoc.p_value.map(p_text)), 3), "",
              "* The odds ratio describes the relationship in the whole sample. It is not evidence of forecasting skill; "
              "the out-of-time scores above are. "
              f"'Franchise and season' clustering uses only {assoc_seasons} seasons, so those intervals are wider.",
              "* The NBA played its first play-in game on 15 August 2020 (2019-20 restart) and formally adopted the play-in tournament in 2022, "
              "after approving its return for 2021-22 (external facts from nba.com/news/play-in-tournament-history, not from the data). The files do not identify play-in games, so qualification is defined "
              "as appearing in the playoff file. The 'before play-in era only' rows (outcome seasons up to 2018-19) check this choice.", ""]
    return lines


def rq4_section():
    comp, cum = T("rq4_comparison"), T("rq4_cumulative")
    pick = lambda outcome, spec: comp[(comp.outcome == outcome) & comp.specification.str.startswith(spec)].iloc[0]
    p5, c5 = pick("playoffs", "main (<25 vs 28-38), within 5"), pick("contender", "main (<25 vs 28-38), within 5")
    p1 = cum[(cum.outcome == "playoffs") & (cum.years_after == 1)].set_index("group").share_reached_by_then
    cols = ["outcome", "specification", "n_low_win", "n_middling", "share_low_win", "share_middling",
            "difference", "ci_low", "ci_high"]
    return ["## 5. RQ4 (exploratory): after a low-win season vs a middling season", "",
            "Low-win = fewer than 25 wins per 82 games. Middling = 28-38 wins per 82 and missed the playoffs. "
            "Outcomes, at least once in the next K seasons: made the playoffs; a 50+ win season per 82 games "
            "('contender'). Only seasons with the full K-season follow-up are used. The files cannot show intent, "
            "so a low-win season is NOT evidence of tanking. Intervals resample whole franchises.", "",
            md(comp[cols]), "",
            f"* Playoffs within 5 seasons: {p5.share_low_win:.1%} of {p5.n_low_win} low-win seasons vs "
            f"{p5.share_middling:.1%} of {p5.n_middling} middling seasons (difference {p5.difference:+.3f}, "
            f"95% interval {p5.ci_low:+.3f} to {p5.ci_high:+.3f}, which {excludes_zero(p5.ci_low, p5.ci_high)}).",
            f"* But the routes differ: one season later, {p1['low_win']:.1%} of low-win teams and "
            f"{p1['middling']:.1%} of middling teams had qualified.",
            f"* 50+ win season within 5: {c5.share_low_win:.1%} vs {c5.share_middling:.1%} (difference "
            f"{c5.difference:+.3f}, {c5.ci_low:+.3f} to {c5.ci_high:+.3f}, which {excludes_zero(c5.ci_low, c5.ci_high)}).",
            "* Samples are small and windows overlap, so treat every row as exploratory. See `rq4_cumulative.png`.", "",
            "**Share that has reached each outcome by each season after:**", "", md(cum), ""]


def limits_section():
    rows = [["Organisational intelligence", "No", "A defined measure (e.g. front-office ratings, tenure, decision audits)"],
            ["Front-office decisions / draft strategy", "No", "Draft picks, trades, salaries, cap data"],
            ["Coaching stability", "No", "Coach names and tenure by season"],
            ["Tanking or rebuilding", "No (no intent, no definition)", "A rule for classifying seasons plus roster and draft data"],
            ["Injuries, player availability, roster turnover", "No", "Player-level data"],
            ["Conference, seed, play-in, tie-breakers", "No", "Standings and conference tables"],
            ["Causes of improvement or decline", "No", "Designs that can separate cause from association"]]
    return ["## 6. What these files cannot measure", "",
            "The two files contain team box scores only (shooting, rebounds, assists, turnovers and similar). "
            "No result in this report is evidence about the hypothesis in the dissertation title.", "",
            md(pd.DataFrame(rows, columns=["Concept", "In the files?", "What would be needed"])), ""]


def reproducibility_section():
    import matplotlib, pandas, scipy, sklearn, statsmodels
    meta = {"python": platform.python_version(), "pandas": pandas.__version__, "numpy": np.__version__,
            "scipy": scipy.__version__, "statsmodels": statsmodels.__version__, "scikit-learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__, "random_seed": c.SEED, "bootstrap_resamples": c.N_BOOT,
            "raw_files_present": c.RAW_AVAILABLE,
            "input_sha256": {p.name: sha(p) for p in
                             ((c.REGULAR_FILE, c.PLAYOFF_FILE) if c.RAW_AVAILABLE else
                              (c.PROCESSED_DIR / "regular_season_clean.csv", c.PROCESSED_DIR / "playoffs_clean.csv"))}}
    (c.REPORT_DIR / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    verification = (c.REPORT_DIR / "verification.txt").read_text(encoding="utf-8").splitlines()
    return ["## 7. Reproducibility", "",
            "Versions, random seed and input-file fingerprints are in `manifest.json`. Independent checks:", "",
            "```", *verification, "```", ""]


def main():
    text = ["# Results report (generated by `make_report.py`)", "",
            "Every figure below is read from `outputs/tables/*.csv`. Do not edit this file by hand; rerun `python run_all.py`.", ""]
    for part in (data_section, rq1_section, rq2_section, rq3_section, rq4_section, limits_section,
                 reproducibility_section):
        text += part()
    (c.REPORT_DIR / "RESULTS_REPORT.md").write_text("\n".join(text), encoding="utf-8")
    print("Wrote RESULTS_REPORT.md")


if __name__ == "__main__":
    main()

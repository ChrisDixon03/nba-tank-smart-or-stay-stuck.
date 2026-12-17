# Tank Smart or Stay Stuck? What NBA Team Data Can and Cannot Tell Us About Rebuilding

Code artefact for the MSc Data Science project report by Christopher Dixon (UWE Bristol, 2026-27).
One command reproduces every table, figure and number in the report.

## How to run it
1. Install Python 3.12 or newer.
2. Copy the two raw CSV files into `data/raw/`:
   `regular_season_totals_2010_2024.csv` and `play_off_totals_2010_2024.csv`.
3. Open a terminal in this folder and run:

       pip install -r requirements.txt
       python run_all.py

It takes about 1.5 minutes. If the raw files are missing, the run starts from the cleaned
copies in `data/processed/` and the report says so.

## What each file does (in running order)
| File | Plain-English job |
|---|---|
| `config.py` | File names, folders, column lists, random seed, number of bootstrap resamples |
| `data_validation.py` | Inspects the raw files and writes a quality report. Changes nothing |
| `prepare_data.py` | Removes duplicate rows (and saves what it removed), fixes data types |
| `feature_engineering.py` | One row per team per season; Four Factors; playoffs; links to next season |
| `descriptive_analysis.py` | Summary tables and charts |
| `stats_utils.py` | Shared tools: clustered regression, franchise bootstrap, within-season z-scores |
| `rq1.py` | RQ1: performance vs qualification in the same season |
| `rq2.py` | RQ2: which Four Factors go with winning, plus diagnostics and robustness checks |
| `rq3.py` | RQ3: does this season predict next season's playoffs (out-of-time) |
| `rq4.py` | RQ4 (exploratory): playoffs and 50-win seasons within 5 years, after a low-win vs a middling season |
| `verify.py` | 18 independent checks; the run stops if any fails |
| `make_report.py` | Writes `outputs/reports/RESULTS_REPORT.md` from the tables only |
| `run_all.py` | Runs all of the above |

## Where to look
* Results: `outputs/reports/RESULTS_REPORT.md` (every number is read from `outputs/tables/`).
* What changed and why, plus viva preparation: `CHANGES_AND_VIVA_GUIDE.md`.
* Checks: `outputs/reports/verification.txt`. Versions and file fingerprints: `outputs/reports/manifest.json`.

## Data source and credit
The raw files come from [NBA-Data-2010-2024](https://github.com/NocturneBear/NBA-Data-2010-2024)
by NocturneBear, released under the MIT licence. Download `regular_season_totals_2010_2024.csv`
and `play_off_totals_2010_2024.csv` from there into `data/raw/`. Cleaned copies are included in
`data/processed/` so the analysis also runs without them.

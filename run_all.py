"""Runs the whole project in order:  python run_all.py

If the two raw CSVs are in data/raw/, everything is rebuilt from them.
If not, the first two steps are skipped and the run starts from the cleaned
copies in data/processed/ (the report then says so).
"""
import time
import config as c
import data_validation, prepare_data, feature_engineering, descriptive_analysis
import rq1, rq2, rq3, rq4, verify, make_report

steps = [feature_engineering, descriptive_analysis, rq1, rq2, rq3, rq4, verify, make_report]
if c.RAW_AVAILABLE:
    steps = [data_validation, prepare_data] + steps
else:
    print("NOTE: raw CSVs not found in data/raw/. Starting from data/processed/ cleaned files.")

for step in steps:
    start = time.time()
    print(f"\n--- {step.__name__} ---")
    step.main()
    print(f"    ({time.time() - start:.0f} s)")

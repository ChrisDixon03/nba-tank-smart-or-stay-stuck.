"""
STEP 2: Clean the two raw files and save cleaned copies.
The raw CSVs are never overwritten.
"""
import pandas as pd
import config as c


def clean(path, label):
    # Load the raw file
    df = pd.read_csv(path)

    # 1. Stop early if a column we rely on is missing
    needed = c.ID_COLUMNS + c.STAT_COLUMNS
    absent = [col for col in needed if col not in df.columns]
    if absent:
        raise ValueError(f"{label}: missing columns {absent}")
    df = df[needed].copy()

    # 2. Remove repeated team-game rows. First PROVE the repeats agree with each
    #    other, so we are not silently throwing away different information.
    before = len(df)
    # Keep a copy of exactly what was removed, so the cleaning can be audited
    df[df.duplicated()].to_csv(c.TABLE_DIR / f"removed_duplicates_{path.stem}.csv", index=False)
    df = df.drop_duplicates()
    if df.duplicated(["GAME_ID", "TEAM_ID"]).any():
        raise ValueError(f"{label}: same game and team with DIFFERENT statistics")
    print(f"{label}: removed {before - len(df)} duplicate rows ({before:,} -> {len(df):,})")

    # 3. Tidy data types. '2010-11' becomes the number 2010
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    df["SEASON_START"] = df["SEASON_YEAR"].str[:4].astype(int)
    df = df[df.SEASON_START.between(c.FIRST_SEASON, c.LAST_SEASON)]

    # 4. Checks that must pass before we go any further
    assert df[needed].isna().sum().sum() == 0, f"{label}: unexpected missing values"
    assert (df.groupby("GAME_ID").size() == 2).all(), f"{label}: a game lacks two teams"
    assert df.WL.isin(["W", "L"]).all(), f"{label}: unexpected result code"

    return df.sort_values(["SEASON_START", "GAME_DATE", "GAME_ID", "TEAM_ID"])


def main():
    clean(c.REGULAR_FILE, "Regular season").to_csv(
        c.PROCESSED_DIR / "regular_season_clean.csv", index=False)
    clean(c.PLAYOFF_FILE, "Playoffs").to_csv(
        c.PROCESSED_DIR / "playoffs_clean.csv", index=False)


if __name__ == "__main__":
    main()

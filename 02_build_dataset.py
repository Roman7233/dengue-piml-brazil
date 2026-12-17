"""Step 2 - clean the raw InfoDengue files into one tidy city x week panel.

Usage:  python 02_build_dataset.py
Output: data/processed/panel.csv
"""
import pandas as pd

from config import CITIES, PROCESSED, RAW_DIR, SEASON_START_WEEK

KEEP = ["data_iniSE", "SE", "casos", "casos_est", "pop", "tempmin", "tempmed", "tempmax",
        "umidmin", "umidmed", "umidmax", "Rt", "nivel", "p_inc100k"]


def clean_city(path, geocode, name):
    df = pd.read_csv(path)
    missing = [c for c in ["data_iniSE", "SE", "casos", "pop"] if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: missing required columns {missing}")
    df = df[[c for c in KEEP if c in df.columns]].copy()
    df["date"] = pd.to_datetime(df["data_iniSE"])
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    df["year"] = df["SE"] // 100
    df["epiweek"] = df["SE"] % 100
    df["season"] = df["year"] + (df["epiweek"] >= SEASON_START_WEEK).astype(int)

    # climate: fill gaps (station outages are common)
    if "tempmed" not in df or df["tempmed"].isna().all():
        df["tempmed"] = (df.get("tempmin") + df.get("tempmax")) / 2
    # incomplete station days: daily range < 3 C means only a few (night) readings were reported
    if {"tempmin", "tempmax"} <= set(df.columns):
        bad = (df["tempmax"] - df["tempmin"]) < 3.0
        df.loc[bad, ["tempmin", "tempmed", "tempmax"]] = float("nan")
        df["station_temp_flagged"] = bad.astype(int)
    for v in ["tempmin", "tempmed", "tempmax", "umidmin", "umidmed", "umidmax"]:
        if v in df:
            s = df[v].interpolate(limit=4, limit_direction="both")
            clim = df.groupby("epiweek")[v].transform("mean")      # weekly climatology fallback
            df[v] = s.fillna(clim)
    df["pop"] = df["pop"].ffill().bfill()

    # ERA5 climate (from 01b_download_climate.py) replaces station climate when available
    cpath = path.parent / f"climate_{geocode}.csv"
    if cpath.exists():
        cl = pd.read_csv(cpath, parse_dates=["date"])
        df = df.merge(cl, on="date", how="left")
        n_miss = df["era5_temp"].isna().sum()
        if n_miss:
            print(f"  {name}: {n_miss} weeks without ERA5 match (kept station values)")
        df["tempmed"] = df["era5_temp"].fillna(df["tempmed"])
        df["umidmed"] = df["era5_rh"].fillna(df["umidmed"])
        df["precip"] = df["era5_precip"]
        df["climate_source"] = "ERA5"
        df = df.drop(columns=["era5_temp", "era5_rh", "era5_precip"])
    else:
        df["climate_source"] = "station"
    df.insert(0, "geocode", geocode)
    df.insert(1, "city", name)
    return df.rename(columns={"casos": "cases", "casos_est": "cases_nowcast", "Rt": "Rt_infodengue"})


def main():
    frames = []
    for geocode, name in CITIES.items():
        p = RAW_DIR / f"{geocode}.csv"
        if not p.exists():
            print(f"skip {name}: {p.name} not found (run 01_download_data.py)")
            continue
        d = clean_city(p, geocode, name)
        frames.append(d)
        flag = int(d["station_temp_flagged"].sum()) if "station_temp_flagged" in d else 0
        print(f"{name:16s} weeks={len(d):4d}  {d.date.min().date()} -> {d.date.max().date()}  "
              f"cases={int(d.cases.sum()):>9,d}  climate={d.climate_source.iloc[0]:7s}  "
              f"bad station weeks={flag}  mean T={d.tempmed.mean():.1f}")
    panel = pd.concat(frames, ignore_index=True)
    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    panel.drop(columns=["data_iniSE"]).to_csv(PROCESSED, index=False)
    print(f"\nwrote {PROCESSED}  ({len(panel)} rows, {panel.geocode.nunique()} cities)")


if __name__ == "__main__":
    main()

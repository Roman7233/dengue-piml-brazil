"""Step 1b - download ERA5 reanalysis climate (temperature, humidity, rainfall) for each city.

Why: InfoDengue's climate comes from airport weather stations, and some stations reported
incomplete data for whole years (e.g. Belo Horizonte and Goiania 2016-2019, where the
'mean' temperature equals the night-time minimum). ERA5 is complete and consistent, and
adds rainfall. Step 2 uses these files automatically when they exist.

Source: Open-Meteo historical weather API (ERA5 / ERA5-Land), free, no account needed.
Usage:  python 01b_download_climate.py
Output: data/raw/climate_<geocode>.csv  (weekly, weeks starting Sunday like InfoDengue)
"""
import time

import pandas as pd
import requests

try:  # operating-system certificate store (campus/company networks)
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

from config import CITIES, CITY_COORDS, CLIMATE_API, RAW_DIR, YEAR_END, YEAR_START

DAILY = ["temperature_2m_mean", "relative_humidity_2m_mean", "precipitation_sum"]


def fetch(lat, lon, retries=4):
    params = dict(latitude=lat, longitude=lon, start_date=f"{YEAR_START - 1}-10-01",
                  end_date=f"{YEAR_END}-12-31", daily=",".join(DAILY), timezone="America/Sao_Paulo")
    for attempt in range(retries):
        try:
            r = requests.get(CLIMATE_API, params=params, timeout=120)
            r.raise_for_status()
            d = pd.DataFrame(r.json()["daily"])
            d["time"] = pd.to_datetime(d["time"])
            return d
        except Exception as e:  # noqa: BLE001
            wait = 10 * (attempt + 1)
            print(f"  attempt {attempt + 1} failed ({e}); retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError("download failed")


def to_weekly(d):
    # InfoDengue epidemiological weeks start on Sunday
    d["week_start"] = d["time"] - pd.to_timedelta((d["time"].dt.dayofweek + 1) % 7, unit="D")
    w = d.groupby("week_start").agg(era5_temp=("temperature_2m_mean", "mean"),
                                    era5_rh=("relative_humidity_2m_mean", "mean"),
                                    era5_precip=("precipitation_sum", "sum"),
                                    n_days=("time", "size")).reset_index()
    return w[w.n_days == 7].drop(columns="n_days").rename(columns={"week_start": "date"})


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for geocode, name in CITIES.items():
        out = RAW_DIR / f"climate_{geocode}.csv"
        if out.exists():
            print(f"{name}: already downloaded")
            continue
        lat, lon = CITY_COORDS[geocode]
        print(f"{name} ({lat}, {lon}) ...")
        w = to_weekly(fetch(lat, lon))
        w.to_csv(out, index=False)
        print(f"  saved {len(w)} weeks  mean T={w.era5_temp.mean():.1f} C  "
              f"min weekly T={w.era5_temp.min():.1f}  annual rain={w.era5_precip.sum() / (len(w) / 52.18):.0f} mm")
        time.sleep(2)   # be polite to the free API


if __name__ == "__main__":
    main()

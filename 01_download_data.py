"""Step 1 - download weekly dengue cases + climate for each city from the InfoDengue API.

Usage:  python 01_download_data.py
Output: data/raw/<geocode>.csv  (one file per municipality, InfoDengue's own columns)
"""
import io
import time

import pandas as pd
import requests

try:  # use the operating system's certificate store (fixes SSL errors on campus/company networks)
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    print("Tip: if you get SSL CERTIFICATE_VERIFY_FAILED errors, run:  python -m pip install truststore")

from config import CITIES, DISEASE, INFODENGUE_API, RAW_DIR, YEAR_END, YEAR_START


def fetch_city(geocode: int, retries: int = 4) -> pd.DataFrame:
    params = dict(geocode=geocode, disease=DISEASE, format="csv",
                  ew_start=1, ew_end=53, ey_start=YEAR_START, ey_end=YEAR_END)
    for attempt in range(retries):
        try:
            r = requests.get(INFODENGUE_API, params=params, timeout=120)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text))
            if df.empty:
                raise ValueError("empty response")
            return df
        except Exception as e:  # noqa: BLE001
            wait = 5 * (attempt + 1)
            print(f"  {geocode}: attempt {attempt + 1} failed ({e}); retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"could not download geocode {geocode}")


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for geocode, name in CITIES.items():
        out = RAW_DIR / f"{geocode}.csv"
        if out.exists():
            print(f"{name}: already downloaded")
            continue
        print(f"{name} ({geocode}) ...")
        df = fetch_city(geocode)
        df.to_csv(out, index=False)
        print(f"  saved {len(df)} weeks -> {out}")
        time.sleep(1)


if __name__ == "__main__":
    main()

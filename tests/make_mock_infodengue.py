"""Create synthetic files in InfoDengue's CSV format (for testing the pipeline offline,
and for the parameter-recovery experiment). Cases are simulated from DenguePIML itself
with KNOWN parameters, which are saved to data/mock_truth.pt.

Usage:  PIML_WORKDIR=synthetic python tests/make_mock_infodengue.py [--cities 3]
(Always set PIML_WORKDIR so mock files never overwrite real downloads.)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CITIES, LAGS, RAW_DIR, SEASON_START_WEEK, TEMP_SMOOTH_WEEKS, WORKDIR  # noqa: E402
from data_utils import lagged  # noqa: E402
from model import DenguePIML  # noqa: E402


def main(n_cities=3, seed=1):
    if WORKDIR.resolve() == Path(__file__).resolve().parents[1]:
        raise SystemExit("Set PIML_WORKDIR (e.g. PIML_WORKDIR=synthetic) so mock data does not overwrite real data.")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dates = pd.date_range("2015-01-04", "2024-12-29", freq="7D")
    W = len(dates)
    t = np.arange(W)
    geos = list(CITIES)[:n_cities]
    pops = rng.uniform(1e6, 6e6, n_cities).round()
    temp = np.stack([24 + rng.uniform(2, 4) * np.sin(2 * np.pi * (t - 40) / 52.18) + rng.normal(0, 0.8, W)
                     for _ in geos])
    hum = np.stack([75 + 10 * np.sin(2 * np.pi * (t - 36) / 52.18) + rng.normal(0, 3, W) for _ in geos])

    # standardised lagged + city-mean features, as data_utils builds them
    feats = []
    for a in (temp, hum):
        z = (a - a.mean()) / a.std()
        feats += [lagged(z, L) for L in LAGS]
        feats.append(np.repeat(z.mean(1, keepdims=True), W, axis=1))
    X = np.stack(feats, -1)

    iso = dates.isocalendar()
    se = (iso.year.to_numpy() * 100 + iso.week.to_numpy()).astype(int)
    season = (se // 100) + ((se % 100) >= SEASON_START_WEEK)
    seasons = np.unique(season)
    sidx = np.searchsorted(seasons, season)

    truth = DenguePIML(n_cities, W, X.shape[-1])
    with torch.no_grad():
        # a smooth, known climate response: more mosquitoes when humid, with lag
        truth.net[0].weight.normal_(0, 0.4)
        truth.net[-1].weight.normal_(0, 0.6)
        truth.log_m0.copy_(torch.tensor(rng.uniform(0.25, 0.6, n_cities)))
        K = truth.rw.shape[1]
        truth.rw.copy_(torch.tensor(np.cumsum(rng.normal(0, 0.08, (n_cities, K)), axis=1)))
        truth.logit_rho.copy_(torch.logit(torch.tensor(rng.uniform(0.06, 0.18, n_cities))))
        truth.log_k.copy_(torch.log(torch.tensor(rng.uniform(4, 12, n_cities))))
        truth.log_omega.copy_(torch.tensor(np.log(1 / 600.0)))
        f = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
        temp_tr = pd.DataFrame(temp.T).rolling(TEMP_SMOOTH_WEEKS, min_periods=1).mean().to_numpy().T
        out = truth(f(X), f(temp_tr), torch.tensor(sidx))
        mu = (truth.rho[:, None] * out["inc"] * f(pops)[:, None]).numpy()
    k = truth.k.detach().numpy()[:, None]
    cases = rng.negative_binomial(k, k / (k + mu + 1e-9))

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for i, g in enumerate(geos):
        df = pd.DataFrame({
            "data_iniSE": dates.strftime("%Y-%m-%d"), "SE": se, "casos_est": cases[i] * 1.0,
            "casos": cases[i], "p_inc100k": cases[i] / pops[i] * 1e5, "Rt": out["Rt"][i].numpy(),
            "pop": pops[i], "tempmin": temp[i] - 4, "tempmed": temp[i], "tempmax": temp[i] + 5,
            "umidmin": hum[i] - 15, "umidmed": hum[i], "umidmax": hum[i] + 12, "nivel": 1,
        }).iloc[::-1]                                      # API returns newest first
        df.loc[df.sample(frac=0.02, random_state=i).index, "tempmed"] = np.nan   # gaps
        df.to_csv(RAW_DIR / f"{g}.csv", index=False)
        print(f"mock {g}: total cases {cases[i].sum():,}  peak {cases[i].max():,}")
    torch.save({"state": truth.state_dict(), "n_weeks": W, "n_feat": X.shape[-1],
                "geos": geos, "m": out["m"], "Rt": out["Rt"], "dates": dates}, WORKDIR / "data" / "mock_truth.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    main(a.cities, a.seed)

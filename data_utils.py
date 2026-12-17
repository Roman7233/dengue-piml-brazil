"""Turn the tidy panel into aligned city x week arrays / tensors for the model."""
import numpy as np
import pandas as pd
import torch

from config import CLIMATE_VARS, LAGS, PROCESSED, TEMP_SMOOTH_WEEKS, TRAIN_END


def load_panel(path=PROCESSED):
    return pd.read_csv(path, parse_dates=["date"])


def _wide(df, col, dates, cities):
    w = df.pivot(index="geocode", columns="date", values=col).reindex(index=cities, columns=dates)
    return w.to_numpy(dtype=float)


def _fill_rows(a):
    """forward/backward fill NaNs along the time axis, then row mean."""
    out = pd.DataFrame(a).T.ffill().bfill().T.to_numpy()
    rowmean = np.nanmean(out, axis=1, keepdims=True)
    return np.where(np.isnan(out), rowmean, out)


def lagged(a, lag):
    if lag == 0:
        return a.copy()
    out = np.empty_like(a)
    out[:, lag:] = a[:, :-lag]
    out[:, :lag] = a[:, :1]
    return out


def build_arrays(df, train_end=TRAIN_END, stats=None):
    """Returns a dict of numpy arrays aligned on a common weekly date index."""
    cities = sorted(df.geocode.unique())
    dates = pd.DatetimeIndex(sorted(df.date.unique()))
    y = _wide(df, "cases", dates, cities)
    pop = _wide(df, "pop", dates, cities)
    pop = np.nanmedian(pop, axis=1)
    temp = _fill_rows(_wide(df, "tempmed", dates, cities))
    # traits respond to recent temperature: short rolling mean (mosquitoes live ~2-4 weeks)
    temp = pd.DataFrame(temp.T).rolling(TEMP_SMOOTH_WEEKS, min_periods=1).mean().to_numpy().T
    climate_vars = [v for v in CLIMATE_VARS if v in df.columns and df[v].notna().any()]
    skipped = sorted(set(CLIMATE_VARS) - set(climate_vars))
    if skipped:
        print(f"note: climate variables not in data and skipped: {skipped}")
    clim = {v: _fill_rows(_wide(df, v, dates, cities)) for v in climate_vars}
    if "precip" in clim:      # rainfall is skewed: model log(1 + mm/week)
        clim["precip"] = np.log1p(np.clip(clim["precip"], 0, None))

    meta = df.drop_duplicates("date").set_index("date").reindex(dates)
    epiweek = meta["epiweek"].to_numpy().astype(int)
    season = meta["season"].to_numpy().astype(int)
    seasons = np.unique(season)
    season_idx = np.searchsorted(seasons, season)

    is_train = dates < pd.Timestamp(train_end)
    if stats is None:  # standardise with training-period statistics only (no leakage)
        stats = {v: (np.nanmean(clim[v][:, is_train]), np.nanstd(clim[v][:, is_train]) + 1e-6)
                 for v in climate_vars}
    feats, names = [], []
    for v in climate_vars:
        z = (clim[v] - stats[v][0]) / stats[v][1]
        for L in LAGS:
            feats.append(lagged(z, L))
            names.append(f"{v}_lag{L}")
        # city's typical climate (static): lets one shared network respond differently in
        # tropical vs temperate cities
        city_mean = np.nanmean(z[:, is_train], axis=1, keepdims=True)
        feats.append(np.repeat(city_mean, z.shape[1], axis=1))
        names.append(f"{v}_citymean")
    X = np.stack(feats, axis=-1)                       # [C, W, F]

    temp_ref = np.nanmean(temp[:, is_train], axis=1) if stats is None or "temp_ref" not in stats \
        else np.asarray(stats["temp_ref"])
    stats["temp_ref"] = temp_ref.tolist()
    rt = _wide(df, "Rt_infodengue", dates, cities) if "Rt_infodengue" in df else np.full_like(y, np.nan)
    names_city = df.drop_duplicates("geocode").set_index("geocode").loc[cities, "city"].tolist()
    return dict(cities=cities, city_names=names_city, dates=dates, y=y, pop=pop, temp=temp, temp_ref=temp_ref,
                clim=clim, climate_vars=climate_vars, X=X, feat_names=names, epiweek=epiweek, season_idx=season_idx,
                seasons=seasons, is_train=is_train, stats=stats, rt_infodengue=rt)


def climatology_future(A, t0):
    """Copy of arrays where climate after week index t0 is replaced by the city's
    week-of-year climatology computed from weeks <= t0 (honest forecasting)."""
    B = dict(A)
    X, temp = A["X"].copy(), A["temp"].copy()
    ew = A["epiweek"]
    for w in range(t0 + 1, X.shape[1]):
        same = np.where((ew[: t0 + 1] == ew[w]))[0]
        if len(same) == 0:
            same = np.array([t0])
        X[:, w, :] = X[:, same, :].mean(axis=1)
        temp[:, w] = temp[:, same].mean(axis=1)
    B["X"], B["temp"] = X, temp
    return B


def to_tensors(A, device="cpu"):
    f = lambda a: torch.tensor(a, dtype=torch.float32, device=device)  # noqa: E731
    return dict(X=f(A["X"]), temp=f(A["temp"]), temp_ref=f(A["temp_ref"]), y=f(A["y"]), pop=f(A["pop"]),
                season_idx=torch.tensor(A["season_idx"], dtype=torch.long, device=device))

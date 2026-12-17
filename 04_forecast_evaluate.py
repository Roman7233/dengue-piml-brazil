"""Step 4 - rolling-origin risk prediction on the held-out seasons, against ML/statistical baselines.

At each forecast origin t0 (every ORIGIN_EVERY weeks of the test period):
  * the PIML model (warm-started) is updated with all cases observed up to t0;
  * future climate is NOT assumed known - it is replaced by the city's week-of-year
    climatology from data up to t0 (switch with --oracle-climate to use observed climate);
  * it predicts cases 1..4 weeks ahead with a negative-binomial predictive distribution,
    and the probability that weekly incidence exceeds THRESH_PER100K (the "risk" output).
Baselines: persistence, historical same-week mean, gradient boosting (quantile + classifier).

Usage:  python 04_forecast_evaluate.py [--finetune 60] [--every 4] [--oracle-climate]
Needs:  results/model_train.pt  (run 03_fit_model.py --range train first)
Outputs: results/forecasts.csv, results/forecast_metrics.csv, figures/forecast_*.png
"""
import argparse

import matplotlib
import numpy as np
import pandas as pd
import torch
from scipy.stats import nbinom
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config as C  # noqa: E402
from data_utils import build_arrays, climatology_future, load_panel, to_tensors  # noqa: E402
from model import fit  # noqa: E402

ANCHOR_WEEKS = 2   # weeks of recent data used to anchor PIML forecasts to the observed level

_fit_mod = __import__("03_fit_model")
make_model = _fit_mod.make_model


# ----------------------------------------------------------------------------- PIML
def piml_forecasts(A, origins, finetune, oracle):
    ckpt = torch.load(C.RESULTS / "model_train.pt", weights_only=False)
    model = make_model(A)
    model.load_state_dict(ckpt["state"])
    H = max(C.HORIZONS)
    thr = C.THRESH_PER100K / 1e5 * A["pop"]
    rows = []
    for n, t0 in enumerate(origins):
        Ac = A if oracle else climatology_future(A, t0)
        T = to_tensors(Ac)
        mask = torch.zeros_like(T["y"], dtype=torch.bool)
        mask[:, : t0 + 1] = True
        fit(model, T, mask, epochs=finetune, lr=C.LR * 0.3, verbose=0)
        with torch.no_grad():
            out = model(T["X"], T["temp"], T["season_idx"], n_weeks=t0 + H + 1, temp_ref=T["temp_ref"])
            mu = (model.rho[:, None] * out["inc"] * T["pop"][:, None]).numpy()
        k = model.k.detach().numpy()
        # observation anchoring: shift the simulated trajectory so it passes through the
        # latest observed level (mean log ratio observed/fitted over the last ANCHOR_WEEKS weeks)
        lo_w = max(0, t0 - ANCHOR_WEEKS + 1)
        ratio = np.log1p(A["y"][:, lo_w:t0 + 1]) - np.log1p(mu[:, lo_w:t0 + 1])
        log_f = np.nan_to_num(np.nanmean(ratio, axis=1))
        for h in C.HORIZONS:
            t = t0 + h
            for name, m in (("PIML", mu[:, t]), ("PIML-anchored", np.expm1(np.log1p(mu[:, t]) + log_f))):
                m = np.clip(m, 1e-6, None)
                p = k / (k + m)
                for i in range(len(A["cities"])):
                    rows.append(dict(method=name, city=A["city_names"][i], origin=A["dates"][t0],
                                     target=A["dates"][t], h=h, y=A["y"][i, t], pred=m[i],
                                     q05=nbinom.ppf(0.05, k[i], p[i]), q95=nbinom.ppf(0.95, k[i], p[i]),
                                     p_exceed=1 - nbinom.cdf(np.floor(thr[i]), k[i], p[i]),
                                     exceed=float(A["y"][i, t] > thr[i]),
                                     Rt_origin=out["Rt"][i, t0].item()))
        print(f"  origin {n + 1}/{len(origins)}  {A['dates'][t0].date()}")
    return rows


# ----------------------------------------------------------------------------- baselines
def supervised_table(A, h):
    y = np.log1p(np.nan_to_num(A["y"]))
    Cn, W, F = A["X"].shape
    rows, idx = [], []
    for i in range(Cn):
        for t in range(3, W - h):
            ew = A["epiweek"][t + h]
            rows.append(np.r_[y[i, t - 3:t + 1][::-1], A["X"][i, t], np.sin(2 * np.pi * ew / 52),
                              np.cos(2 * np.pi * ew / 52), i])
            idx.append((i, t))
    return np.array(rows), np.array(idx)


def baseline_forecasts(A, origins):
    rows = []
    thr = C.THRESH_PER100K / 1e5 * A["pop"]
    train_w = np.where(A["is_train"])[0]
    clim = {}
    for i in range(len(A["cities"])):
        s = pd.Series(A["y"][i, train_w]).groupby(A["epiweek"][train_w]).mean()
        clim[i] = s
    for h in C.HORIZONS:
        Xs, idx = supervised_table(A, h)
        target_t = idx[:, 1] + h
        yt = np.log1p(A["y"][idx[:, 0], target_t])
        ok_tr = A["is_train"][target_t] & ~np.isnan(yt)
        cat = np.zeros(Xs.shape[1], bool)
        cat[-1] = True
        q = {}
        for a in (0.05, 0.5, 0.95):
            q[a] = HistGradientBoostingRegressor(loss="quantile", quantile=a, max_iter=300,
                                                 learning_rate=0.05, categorical_features=cat,
                                                 random_state=0).fit(Xs[ok_tr], yt[ok_tr])
        ex_tr = (A["y"][idx[:, 0], target_t] > thr[idx[:, 0]])[ok_tr]
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, categorical_features=cat,
                                             random_state=0).fit(Xs[ok_tr], ex_tr) if ex_tr.any() and not ex_tr.all() else None
        lookup = {(i, t): r for r, (i, t) in enumerate(idx)}
        for t0 in origins:
            t = t0 + h
            for i in range(len(A["cities"])):
                y_obs = A["y"][i, t]
                base = dict(city=A["city_names"][i], origin=A["dates"][t0], target=A["dates"][t], h=h,
                            y=y_obs, exceed=float(y_obs > thr[i]))
                r = lookup[(i, t0)]
                xr = Xs[r:r + 1]
                pg = clf.predict_proba(xr)[0, 1] if clf is not None else float(ex_tr.mean())
                rows.append(dict(base, method="GradientBoosting", pred=np.expm1(q[0.5].predict(xr)[0]),
                                 q05=np.expm1(q[0.05].predict(xr)[0]), q95=np.expm1(q[0.95].predict(xr)[0]),
                                 p_exceed=pg))
                yp = A["y"][i, t0]
                rows.append(dict(base, method="Persistence", pred=yp, q05=np.nan, q95=np.nan,
                                 p_exceed=float(yp > thr[i])))
                c = clim[i].get(A["epiweek"][t], np.nan)
                rows.append(dict(base, method="SameWeekMean", pred=c, q05=np.nan, q95=np.nan,
                                 p_exceed=float(c > thr[i])))
    return rows


# ----------------------------------------------------------------------------- ensembles
def add_ensembles(df, partner="GradientBoosting"):
    """Equal-weight combination of each PIML variant with gradient boosting:
    geometric mean of point forecasts, outer envelope of the 90% intervals,
    mean of exceedance probabilities."""
    key = ["city", "origin", "h"]
    g = df[df.method == partner].set_index(key)
    out = []
    for base in ("PIML", "PIML-anchored"):
        p = df[df.method == base].set_index(key)
        if p.empty or g.empty:
            continue
        gg = g.reindex(p.index)
        e = p[["target", "y", "exceed"]].copy()
        e["pred"] = np.expm1(0.5 * np.log1p(p.pred.clip(lower=0)) + 0.5 * np.log1p(gg.pred.clip(lower=0)))
        e["q05"] = np.minimum(p.q05, gg.q05.clip(lower=0))
        e["q95"] = np.maximum(p.q95, gg.q95)
        e["p_exceed"] = 0.5 * p.p_exceed + 0.5 * gg.p_exceed
        e["method"] = f"{base}+GB"
        out.append(e.reset_index())
    return pd.concat([df] + out, ignore_index=True) if out else df


# ----------------------------------------------------------------------------- metrics
def metrics(df):
    out = []
    for (m, h), g in df.dropna(subset=["y"]).groupby(["method", "h"]):
        r = dict(method=m, h=h, n=len(g),
                 MAE=np.mean(np.abs(g.y - g.pred)),
                 MAE_log=np.mean(np.abs(np.log1p(g.y) - np.log1p(g.pred.clip(lower=0)))),
                 coverage90=np.mean((g.y >= g.q05) & (g.y <= g.q95)) if g.q05.notna().all() else np.nan,
                 Brier=np.mean((g.p_exceed - g.exceed) ** 2),
                 AUC=roc_auc_score(g.exceed, g.p_exceed) if g.exceed.nunique() == 2 else np.nan)
        out.append(r)
    return pd.DataFrame(out)


def plots(df, met):
    C.FIGS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.3))
    for j, col in enumerate(["MAE_log", "Brier", "AUC"]):
        for m, g in met.groupby("method"):
            ax[j].plot(g.h, g[col], "o-", label=m)
        ax[j].set_xlabel("horizon (weeks)")
        ax[j].set_title(col)
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(C.FIGS / "forecast_skill_by_horizon.png", dpi=150)
    plt.close(fig)

    h = 2
    cities = df.city.unique()
    fig, ax = plt.subplots(len(cities), 1, figsize=(10, 2.3 * len(cities)), squeeze=False)
    for i, c in enumerate(cities):
        g = df[(df.city == c) & (df.h == h)]
        p = g[g.method == "PIML"]
        b = g[g.method == "GradientBoosting"]
        a = ax[i, 0]
        a.plot(p.target, p.y, "k.-", ms=3, lw=0.6, label="observed")
        a.fill_between(p.target, p.q05, p.q95, alpha=0.3, color="#3182bd", lw=0)
        a.plot(p.target, p.pred, "-", color="#08519c", label="PIML (90% PI)")
        a.plot(b.target, b.pred, "--", color="#e6550d", label="Gradient boosting")
        a.set_ylabel(c, fontsize=8)
    ax[0, 0].legend(fontsize=7)
    ax[0, 0].set_title(f"{h}-week-ahead forecasts, test seasons")
    fig.tight_layout()
    fig.savefig(C.FIGS / "forecast_h2_by_city.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--finetune", type=int, default=C.FINETUNE_EPOCHS)
    ap.add_argument("--every", type=int, default=C.ORIGIN_EVERY)
    ap.add_argument("--oracle-climate", action="store_true")
    args = ap.parse_args()
    ckpt = torch.load(C.RESULTS / "model_train.pt", weights_only=False)
    A = build_arrays(load_panel(), stats=ckpt["stats"])
    test = np.where(~A["is_train"])[0]
    H = max(C.HORIZONS)
    origins = list(range(test[0] - 1, len(A["dates"]) - H - 1, args.every))
    print(f"{len(origins)} forecast origins from {A['dates'][origins[0]].date()} to {A['dates'][origins[-1]].date()}")

    rows = piml_forecasts(A, origins, args.finetune, args.oracle_climate)
    rows += baseline_forecasts(A, origins)
    df = add_ensembles(pd.DataFrame(rows))
    df.to_csv(C.RESULTS / "forecasts.csv", index=False)
    met = metrics(df)
    met.to_csv(C.RESULTS / "forecast_metrics.csv", index=False)
    print(met.round(3).to_string(index=False))
    plots(df, met)


if __name__ == "__main__":
    main()

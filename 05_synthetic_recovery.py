"""Step 5 - identifiability / parameter-recovery experiment (a standard section for PIML papers).

Simulates InfoDengue-format data from the model with KNOWN parameters, refits a fresh model
and reports how well reporting rate, dispersion, immunity duration, mosquito density m(t)
and R_t are recovered. Runs entirely inside ./synthetic so real data are never touched.

Usage:  python 05_synthetic_recovery.py [--cities 3] [--seed 1] [--epochs 800]
Outputs: synthetic/results/synthetic_recovery.csv, synthetic/results/figures/recovery.png
"""
import argparse
import importlib
import os
import sys

os.environ.setdefault("PIML_WORKDIR", "synthetic")

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config as C  # noqa: E402
from data_utils import build_arrays, load_panel, to_tensors  # noqa: E402
from model import DenguePIML, fit  # noqa: E402

sys.path.insert(0, str(C.ROOT / "tests"))
mock = importlib.import_module("make_mock_infodengue")
build = importlib.import_module("02_build_dataset")
make_model = importlib.import_module("03_fit_model").make_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    a = ap.parse_args()
    mock.main(a.cities, a.seed)
    build.main()
    truth_ck = torch.load(C.WORKDIR / "data" / "mock_truth.pt", weights_only=False)
    truth = DenguePIML(a.cities, truth_ck["n_weeks"], truth_ck["n_feat"])
    truth.load_state_dict(truth_ck["state"])

    A = build_arrays(load_panel())
    T = to_tensors(A)
    order = [truth_ck["geos"].index(g) for g in A["cities"]]        # align city order
    torch.manual_seed(a.seed + 100)
    model = make_model(A)
    fit(model, T, torch.ones_like(T["y"], dtype=torch.bool), epochs=a.epochs, lr=C.LR)
    with torch.no_grad():
        est = model(T["X"], T["temp"], T["season_idx"], temp_ref=T["temp_ref"])

    m_true, rt_true = truth_ck["m"][order].numpy(), truth_ck["Rt"][order].numpy()
    m_est, rt_est = est["m"].numpy(), est["Rt"].numpy()
    rows = []
    for j, i in enumerate(order):
        rows.append(dict(city=A["city_names"][j],
                         rho_true=truth.rho[i].item(), rho_est=model.rho[j].item(),
                         k_true=truth.k[i].item(), k_est=model.k[j].item(),
                         corr_log_m=np.corrcoef(np.log(m_true[j]), np.log(m_est[j]))[0, 1],
                         corr_Rt=np.corrcoef(rt_true[j], rt_est[j])[0, 1],
                         MAE_Rt=np.mean(np.abs(rt_true[j] - rt_est[j]))))
    res = pd.DataFrame(rows)
    res["immunity_days_true"] = 1 / truth.omega.item()
    res["immunity_days_est"] = 1 / model.omega.item()
    res["alpha_true"] = truth.alpha.item()
    res["alpha_est"] = model.alpha.item()
    C.FIGS.mkdir(parents=True, exist_ok=True)
    res.to_csv(C.RESULTS / "synthetic_recovery.csv", index=False)
    print(res.round(3).to_string(index=False))

    n = len(order)
    fig, ax = plt.subplots(n, 2, figsize=(12, 2.2 * n), squeeze=False, sharex=True)
    for j in range(n):
        ax[j, 0].plot(A["dates"], m_true[j], "k", lw=1, label="true m(t)")
        ax[j, 0].plot(A["dates"], m_est[j], "C1", lw=1, label="estimated")
        ax[j, 1].plot(A["dates"], rt_true[j], "k", lw=1, label="true $R_t$")
        ax[j, 1].plot(A["dates"], rt_est[j], "C1", lw=1, label="estimated")
        ax[j, 0].set_ylabel(A["city_names"][j], fontsize=8)
    ax[0, 0].legend(fontsize=7)
    ax[0, 1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(C.FIGS / "recovery.png", dpi=150)


if __name__ == "__main__":
    main()

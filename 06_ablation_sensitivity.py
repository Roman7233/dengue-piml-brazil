"""Step 6 - ablation study and prior-sensitivity analysis.

Refits the model to all seasons with one component switched off (ablation) or one prior
changed (sensitivity), and compares fit quality and estimated parameters with the full model.

Variants
  full                 the model as in the paper (re-uses results/model_all.pt if present)
  no_nn                no neural network: climate acts only through the thermal traits
  no_microclimate      traits at outdoor temperature (kappa = 1, delta = 0)
  no_thermal           traits fixed at each city's mean temperature (no temperature physics)
  homogeneous_mixing   alpha = 1 (mass action)
  rho_prior_0.05       prior mean of reporting probability 0.05 instead of 0.10
  rho_prior_0.20       prior mean of reporting probability 0.20 instead of 0.10

Each variant takes as long as one full fit (step 3). Finished variants are skipped, so the
work can be split over several sessions, e.g.
  python 06_ablation_sensitivity.py --variants no_nn no_microclimate no_thermal
  python 06_ablation_sensitivity.py --variants homogeneous_mixing rho_prior_0.05 rho_prior_0.20
Running it again with no arguments only rebuilds the summary table from saved fits.

Outputs: results/ablation/model_<variant>.pt, results/ablation/ablation_summary.csv,
         results/ablation/params_<variant>.csv
"""
import argparse
import importlib

import numpy as np
import pandas as pd
import torch
from scipy.stats import nbinom

import config as C
from data_utils import build_arrays, load_panel, to_tensors
from model import fit, nb_nll

make_model = importlib.import_module("03_fit_model").make_model

VARIANTS = {
    "full": {},
    "no_nn": {"use_nn": False},
    "no_microclimate": {"microclimate": False},
    "no_thermal": {"thermal": False},
    "homogeneous_mixing": {"mixing": False},
    "rho_prior_0.05": {"rho_prior": 0.05},
    "rho_prior_0.20": {"rho_prior": 0.20},
}
OUT = C.RESULTS / "ablation"


def evaluate(name, model, A, T):
    """Fit diagnostics on all weeks + estimated parameters."""
    with torch.no_grad():
        out = model(T["X"], T["temp"], T["season_idx"], temp_ref=T["temp_ref"])
        mu = (model.rho[:, None] * out["inc"] * T["pop"][:, None])
        y = T["y"]
        ok = ~torch.isnan(y)
        nll = nb_nll(torch.nan_to_num(y), mu, model.k[:, None])[ok]
    mu, y, okn = mu.numpy(), A["y"], ok.numpy()
    k = model.k.detach().numpy()[:, None]
    p = k / (k + mu)
    lo, hi = nbinom.ppf(0.05, k, p), nbinom.ppf(0.95, k, p)
    cover = np.mean(((y >= lo) & (y <= hi))[okn])
    corr = [np.corrcoef(np.log1p(y[i][okn[i]]), np.log1p(mu[i][okn[i]]))[0, 1] for i in range(len(A["cities"]))]
    rt = out["Rt"].numpy()
    rti = A["rt_infodengue"]
    rcorr = [np.corrcoef(rt[i][~np.isnan(rti[i])], rti[i][~np.isnan(rti[i])])[0, 1] for i in range(len(A["cities"]))]
    row = dict(variant=name, total_nll=nll.sum().item(), nll_per_obs=nll.mean().item(),
               mean_corr_log_fit=np.mean(corr), min_corr_log_fit=np.min(corr),
               coverage90=cover, mean_corr_Rt_InfoDengue=np.mean(rcorr),
               reporting_rho_median=float(np.median(model.rho.detach().numpy())),
               reporting_rho_min=float(model.rho.min().detach()), reporting_rho_max=float(model.rho.max().detach()),
               immunity_days=1 / model.omega.item(), alpha=model.alpha.item(),
               kappa=model.kappa.item(), delta=model.delta_eff.item(),
               nb_k_median=float(np.median(model.k.detach().numpy())))
    par = pd.DataFrame({"city": A["city_names"], "reporting_rho": model.rho.detach().numpy(),
                        "nb_size_k": model.k.detach().numpy(), "corr_log_fit": corr,
                        "corr_Rt_InfoDengue": rcorr})
    return row, par


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=None,
                    help=f"subset of {list(VARIANTS)} (default: all)")
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    args = ap.parse_args()
    todo = args.variants if args.variants is not None else list(VARIANTS)
    bad = [v for v in todo if v not in VARIANTS]
    if bad:
        raise SystemExit(f"unknown variants {bad}; choose from {list(VARIANTS)}")
    OUT.mkdir(parents=True, exist_ok=True)

    A = build_arrays(load_panel())
    T = to_tensors(A)
    mask = torch.ones_like(T["y"], dtype=torch.bool)

    for name in todo:
        path = OUT / f"model_{name}.pt"
        if path.exists():
            print(f"{name}: already fitted, skipping")
            continue
        if name == "full" and (C.RESULTS / "model_all.pt").exists():
            ck = torch.load(C.RESULTS / "model_all.pt", weights_only=False)
            torch.save({"state": ck["state"], "variant": name}, path)
            print("full: re-using results/model_all.pt")
            continue
        print(f"\n=== fitting variant: {name} ===")
        torch.manual_seed(0)
        model = make_model(A, **VARIANTS[name])
        fit(model, T, mask, epochs=args.epochs, lr=C.LR)
        torch.save({"state": model.state_dict(), "variant": name}, path)

    rows = []
    for name, kw in VARIANTS.items():
        path = OUT / f"model_{name}.pt"
        if not path.exists():
            continue
        model = make_model(A, **kw)
        model.load_state_dict(torch.load(path, weights_only=False)["state"])
        row, par = evaluate(name, model, A, T)
        rows.append(row)
        par.to_csv(OUT / f"params_{name}.csv", index=False)
    if not rows:
        print("no fitted variants yet")
        return
    summ = pd.DataFrame(rows)
    if "full" in set(summ.variant):
        ref = summ.loc[summ.variant == "full", "total_nll"].iloc[0]
        summ.insert(2, "delta_nll_vs_full", summ.total_nll - ref)
    summ.to_csv(OUT / "ablation_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n" + summ.round(3).to_string(index=False))
    print(f"\nsaved {OUT / 'ablation_summary.csv'}")


if __name__ == "__main__":
    main()

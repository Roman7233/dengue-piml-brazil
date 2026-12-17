"""Step 3 - fit the physics-informed model; export parameters, fitted curves and figures.

Usage:
  python 03_fit_model.py --range train     # fit training seasons only (used by step 4)
  python 03_fit_model.py --range all       # fit everything (parameter-estimation results)
Options: --epochs N  --seed S
Outputs (results/): model_<range>.pt, params_<range>.csv, fitted_<range>.csv, figures/*.png
"""
import argparse

import matplotlib
import numpy as np
import pandas as pd
import torch
from scipy.stats import nbinom

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config as C  # noqa: E402
from data_utils import build_arrays, load_panel, to_tensors  # noqa: E402
from model import DenguePIML, fit, r0_thermal  # noqa: E402


def make_model(A, **overrides):
    """overrides: e.g. use_nn=False, rho_prior=0.05 (used by 06_ablation_sensitivity.py)."""
    kw = dict(hidden=C.HIDDEN, steps_per_week=C.STEPS_PER_WEEK, rho_prior=C.RHO_PRIOR,
              rho_prior_sd=C.RHO_PRIOR_SD, omega_prior_days=C.OMEGA_PRIOR_DAYS,
              knot_weeks=C.RW_KNOT_WEEKS, rw_sd=C.RW_SD)
    kw.update(overrides)
    return DenguePIML(len(A["cities"]), len(A["dates"]), A["X"].shape[-1], **kw)


def export(model, A, T, tag):
    C.FIGS.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        out = model(T["X"], T["temp"], T["season_idx"], temp_ref=T["temp_ref"])
        mu = (model.rho[:, None] * out["inc"] * T["pop"][:, None]).numpy()
    k = model.k.detach().numpy()[:, None]
    p = k / (k + mu)
    lo, hi = nbinom.ppf(0.05, k, p), nbinom.ppf(0.95, k, p)

    # ---------------- parameters
    par = pd.DataFrame({
        "geocode": A["cities"], "city": A["city_names"],
        "reporting_rho": model.rho.detach().numpy(),
        "nb_size_k": model.k.detach().numpy(),
        "m0_mosq_per_human": torch.exp(model.log_m0).detach().numpy(),
        "import_foi_per_day": torch.exp(model.log_import).detach().numpy(),
        "immunity_days_1_over_omega": 1 / model.omega.item(),
        "mixing_alpha": model.alpha.item(),
        "microclimate_kappa": model.kappa.item(), "indoor_warming_delta_C": model.delta.item(),
        "mean_R0": out["R0"].mean(1).numpy(), "max_Rt": out["Rt"].max(1).values.numpy(),
    })
    par.to_csv(C.RESULTS / f"params_{tag}.csv", index=False)

    # ---------------- fitted series
    with torch.no_grad():
        clim_eff = model.climate_effect(T["X"]).numpy()
        resid = model.residual(T["X"].shape[1]).numpy()
    rows = []
    for i, g in enumerate(A["cities"]):
        rows.append(pd.DataFrame({
            "geocode": g, "city": A["city_names"][i], "date": A["dates"], "cases": A["y"][i],
            "fitted": mu[i], "pi05": lo[i], "pi95": hi[i], "Rt_model": out["Rt"][i].numpy(),
            "Rt_infodengue": A["rt_infodengue"][i], "m_t": out["m"][i].numpy(),
            "susceptible_frac": out["Sh"][i].numpy(), "climate_log_effect": clim_eff[i],
            "residual_log_transmission": resid[i], "temp_outdoor": A["temp"][i],
            "temp_effective": out["T_eff"][i].numpy(), "train": A["is_train"]}))
    fitted = pd.concat(rows)
    fitted.to_csv(C.RESULTS / f"fitted_{tag}.csv", index=False)

    # ---------------- figures
    n = len(A["cities"])
    fig, ax = plt.subplots(n, 1, figsize=(11, 2.4 * n), sharex=True, squeeze=False)
    for i in range(n):
        a = ax[i, 0]
        a.fill_between(A["dates"], lo[i], hi[i], color="#9ecae1", alpha=0.6, lw=0, label="90% PI")
        a.plot(A["dates"], mu[i], color="#08519c", lw=1.2, label="PIML fit")
        a.plot(A["dates"], A["y"][i], ".", ms=2.5, color="#cb181d", label="notified cases")
        if (~A["is_train"]).any():
            a.axvspan(A["dates"][~A["is_train"]][0], A["dates"][-1], color="grey", alpha=0.08)
        a.set_ylabel(A["city_names"][i], fontsize=8)
        a.set_yscale("symlog", linthresh=10)
    ax[0, 0].legend(loc="upper left", fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(C.FIGS / f"fit_{tag}.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(n, 1, figsize=(11, 2.0 * n), sharex=True, squeeze=False)
    for i in range(n):
        ax[i, 0].plot(A["dates"], out["Rt"][i].numpy(), lw=1.1, label="PIML mechanistic $R_t$")
        ax[i, 0].plot(A["dates"], A["rt_infodengue"][i], lw=0.8, alpha=0.7, label="InfoDengue $R_t$")
        ax[i, 0].axhline(1, color="k", lw=0.5, ls="--")
        ax[i, 0].set_ylim(0, 3)
        ax[i, 0].set_ylabel(A["city_names"][i], fontsize=8)
    ax[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(C.FIGS / f"rt_{tag}.png", dpi=150)
    plt.close(fig)

    # learned climate response (partial dependence, all lags of one variable shifted together)
    F = A["X"].shape[-1]
    z = torch.linspace(-2.5, 2.5, 101)
    cv = A["climate_vars"]
    fig, ax = plt.subplots(1, len(cv), figsize=(4.5 * len(cv), 3.2), squeeze=False)
    for j, v in enumerate(cv):
        Xg = torch.zeros(101, F)
        cols = [q for q, nm in enumerate(A["feat_names"]) if nm.startswith(v + "_lag")]
        Xg[:, cols] = z[:, None]
        with torch.no_grad():
            eff = torch.exp(model.climate_effect(Xg)).numpy()
        mean, sd = A["stats"][v]
        xv = z.numpy() * sd + mean
        if v == "precip":
            xv = np.expm1(xv)
        ax[0, j].plot(xv, eff)
        ax[0, j].set_xlabel({"precip": "rainfall (mm/week)", "tempmed": "temperature (°C)",
                             "umidmed": "relative humidity (%)"}.get(v, v))
        ax[0, j].set_ylabel("multiplier on mosquito density m(t)")
    fig.tight_layout()
    fig.savefig(C.FIGS / f"climate_response_{tag}.png", dpi=150)
    plt.close(fig)

    Tg = torch.linspace(12, 38, 200)
    r0 = r0_thermal(Tg).numpy()
    plt.figure(figsize=(4.5, 3.2))
    plt.plot(Tg, r0 / r0.max())
    plt.xlabel("temperature (°C)")
    plt.ylabel("relative R0(T)  (physics prior)")
    plt.title(f"peak at {Tg[r0.argmax()]:.1f} °C", fontsize=9)
    plt.tight_layout()
    plt.savefig(C.FIGS / "thermal_R0_curve.png", dpi=150)
    plt.close()

    # in-sample summary
    ok = ~np.isnan(A["y"])
    cover = np.mean((A["y"][ok] >= lo[ok]) & (A["y"][ok] <= hi[ok]))
    r = [np.corrcoef(np.log1p(A["y"][i][ok[i]]), np.log1p(mu[i][ok[i]]))[0, 1] for i in range(n)]
    rt_ok = ~np.isnan(A["rt_infodengue"])
    rt_r = [np.corrcoef(out["Rt"][i].numpy()[rt_ok[i]], A["rt_infodengue"][i][rt_ok[i]])[0, 1]
            if rt_ok[i].sum() > 10 else np.nan for i in range(n)]
    print(f"\n90% PI coverage (all weeks): {cover:.3f}")
    for i in range(n):
        print(f"  {A['city_names'][i]:16s} corr(log cases, log fit)={r[i]:.3f}   corr(Rt model, Rt InfoDengue)={rt_r[i]:.3f}")
    print(par.iloc[:, :8].to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--range", choices=["train", "all"], default="train")
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    C.RESULTS.mkdir(parents=True, exist_ok=True)

    A = build_arrays(load_panel())
    T = to_tensors(A)
    mask = torch.ones_like(T["y"], dtype=torch.bool)
    if args.range == "train":
        mask[:, ~torch.tensor(A["is_train"])] = False
    print(f"{len(A['cities'])} cities, {len(A['dates'])} weeks, {mask.sum().item()} observations in likelihood")

    model = make_model(A)
    hist = fit(model, T, mask, epochs=args.epochs, lr=C.LR)
    torch.save({"state": model.state_dict(), "stats": A["stats"], "hist": hist}, C.RESULTS / f"model_{args.range}.pt")
    export(model, A, T, args.range)


if __name__ == "__main__":
    main()

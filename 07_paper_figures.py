"""Step 7 - publication-quality figures for the paper (PDF vector + 300-dpi PNG).

Reads results produced by steps 3-6 and writes results/figures/paper/:
  fig2_fit.pdf/.png          observed vs fitted weekly cases, 10 cities, two-column grid
  fig3_climate.pdf/.png      learned climate response (needs results/model_all.pt)
  fig4_rt.pdf/.png           mechanistic R_t vs InfoDengue R_t, two-column grid
  fig5_forecast_skill.*      forecast skill by horizon (if results/forecast_metrics.csv exists)
  fig6_forecast_2024.*       2-week-ahead forecasts in the 2023-2024 seasons (if forecasts.csv exists)
and results/climate_share.csv (variance decomposition, Table 4 of the paper).

Usage:  python 07_paper_figures.py
"""
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402

import config as C  # noqa: E402

OUT = C.FIGS / "paper"
# validated categorical slots (light surface): 1 blue, 2 orange; neutral ink for observations
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"
BAND = "#cce3fd"
# geographic order: North -> Northeast -> Centre-West -> Southeast -> South
ORDER = ["Manaus", "Fortaleza", "Recife", "Salvador", "Brasilia", "Goiania",
         "Belo Horizonte", "Rio de Janeiro", "Sao Paulo", "Curitiba"]
LABEL = {"Brasilia": "Brasília", "Goiania": "Goiânia", "Sao Paulo": "São Paulo"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.labelcolor": INK, "axes.titlecolor": INK, "pdf.fonttype": 42,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT / name}.pdf/.png")


def city_grid(height=9.2, years=2):
    fig, axes = plt.subplots(5, 2, figsize=(7.2, height), sharex=True)
    for ax in axes.ravel():
        ax.xaxis.set_major_locator(mdates.YearLocator(years))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    return fig, axes.ravel(order="F")          # fill columns: left = north, right = south


def shade_test(ax, df):
    test = df.loc[~df["train"].astype(bool), "date"]
    if len(test):
        ax.axvspan(test.min(), test.max(), color="#f2f2f2", lw=0, zorder=0)


def panel_title(ax, i, city):
    ax.set_title(f"({'abcdefghij'[i]}) {LABEL.get(city, city)}", loc="left", pad=3, fontweight="bold")


def fig_fit(f):
    fig, axes = city_grid()
    for i, city in enumerate(ORDER):
        ax, d = axes[i], f[f.city == city].sort_values("date")
        if d.empty:
            ax.set_visible(False)
            continue
        shade_test(ax, d)
        lo = d.pi05.clip(lower=0.8)
        ax.fill_between(d.date, lo, d.pi95.clip(lower=0.8), color=BAND, lw=0, zorder=1)
        ax.plot(d.date, d.fitted.clip(lower=0.8), color=BLUE, lw=1.4, zorder=3)
        ax.scatter(d.date, d.cases.clip(lower=0.8), s=2.2, color=INK, lw=0, zorder=4)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(mticker.LogLocator(base=10, numticks=6))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else ""))
        ax.grid(axis="y", color=GRID, lw=0.6)
        panel_title(ax, i, city)
    for ax in axes[:5]:
        ax.set_ylabel("weekly cases")
    handles = [plt.Line2D([], [], color=INK, marker="o", ls="", ms=3, label="Notified cases"),
               plt.Line2D([], [], color=BLUE, lw=1.6, label="Model fit"),
               plt.Rectangle((0, 0), 1, 1, color=BAND, label="90% prediction interval"),
               plt.Rectangle((0, 0), 1, 1, color="#f2f2f2", label="Held-out seasons (2023–2024)")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.975), h_pad=0.6)
    save(fig, "fig2_fit")


def fig_rt(f):
    fig, axes = city_grid()
    for i, city in enumerate(ORDER):
        ax, d = axes[i], f[f.city == city].sort_values("date")
        if d.empty:
            ax.set_visible(False)
            continue
        ax.axhline(1, color=MUTED, lw=0.8, ls=(0, (3, 3)), zorder=1)
        ax.plot(d.date, d.Rt_infodengue, color=ORANGE, lw=0.6, alpha=0.75, zorder=2)
        ax.plot(d.date, d.Rt_model, color=BLUE, lw=1.4, zorder=3)
        ax.set_ylim(0, 3.2)
        ax.yaxis.set_major_locator(mticker.MultipleLocator(1))
        ax.grid(axis="y", color=GRID, lw=0.6)
        rt = d[["Rt_model", "Rt_infodengue"]].dropna()
        r = np.corrcoef(rt.Rt_model, rt.Rt_infodengue)[0, 1]
        panel_title(ax, i, city)
        ax.set_title(f"r = {r:.2f}", loc="right", pad=3, color=MUTED, fontsize=7.5)
    for ax in axes[:5]:
        ax.set_ylabel("$R_t$")
    handles = [plt.Line2D([], [], color=BLUE, lw=1.6, label="Physics-informed model"),
               plt.Line2D([], [], color=ORANGE, lw=1.0, label="InfoDengue (case-based)")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.975), h_pad=0.6)
    save(fig, "fig4_rt")


def fig_climate():
    import torch
    from data_utils import build_arrays, load_panel
    mk = __import__("03_fit_model").make_model
    path = C.RESULTS / "model_all.pt"
    if not path.exists():
        print("skip fig3: results/model_all.pt not found")
        return
    ck = torch.load(path, weights_only=False)
    A = build_arrays(load_panel(), stats=ck["stats"])
    model = mk(A)
    model.load_state_dict(ck["state"])
    cv = A["climate_vars"]
    names = {"tempmed": "Temperature (°C)", "umidmed": "Relative humidity (%)", "precip": "Rainfall (mm/week)"}
    fig, axes = plt.subplots(1, len(cv), figsize=(7.2, 2.3), sharey=True)
    axes = np.atleast_1d(axes)
    z = torch.linspace(-2.0, 2.5, 121)
    for j, v in enumerate(cv):
        Xg = torch.zeros(121, A["X"].shape[-1])
        cols = [q for q, nm in enumerate(A["feat_names"]) if nm.startswith(v + "_lag")]
        Xg[:, cols] = z[:, None]
        with torch.no_grad():
            eff = torch.exp(model.climate_effect(Xg)).numpy()
        mean, sd = A["stats"][v]
        x = z.numpy() * sd + mean
        if v == "precip":
            x = np.expm1(x)
        lo, hi = np.percentile(A["clim"][v], [1, 99])          # observed range
        if v == "precip":
            lo, hi = np.expm1(lo), np.expm1(hi)
        keep = (x >= lo) & (x <= hi)
        axes[j].plot(x[keep], eff[keep] / eff[keep].min(), color=BLUE, lw=1.8)
        axes[j].set_xlabel(names.get(v, v))
        axes[j].grid(color=GRID, lw=0.6)
        axes[j].set_title(f"({'abc'[j]})", loc="left", fontweight="bold")
    axes[0].set_ylabel("Relative mosquito density\n(× lowest value)")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig3_climate")


def fig_forecast():
    met_p, fc_p = C.RESULTS / "forecast_metrics.csv", C.RESULTS / "forecasts.csv"
    if not met_p.exists():
        print("skip fig5/fig6: run 04_forecast_evaluate.py first")
        return
    met = pd.read_csv(met_p)
    colors = {"PIML-anchored": BLUE, "GradientBoosting": ORANGE, "PIML-anchored+GB": "#7d3ac1",
              "Persistence": "#00b894", "SameWeekMean": "#9e9e9e", "PIML": "#8fbff3"}
    labels = {"PIML-anchored": "Physics-informed (anchored)", "GradientBoosting": "Gradient boosting",
              "PIML-anchored+GB": "Combined (PI + GB)", "Persistence": "Persistence",
              "SameWeekMean": "Same-week mean", "PIML": "Physics-informed (raw)"}
    panels = [("MAE_log", "MAE, log(1 + cases)", "lower is better"),
              ("Brier", "Brier score", "lower is better"), ("AUC", "AUC", "higher is better")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for j, (col, ttl, note) in enumerate(panels):
        ax = axes[j]
        for m in ["PIML-anchored+GB", "PIML-anchored", "GradientBoosting", "Persistence", "PIML", "SameWeekMean"]:
            g = met[met.method == m].sort_values("h")
            if len(g) and g[col].notna().any():
                ax.plot(g.h, g[col], marker="o", ms=4, lw=1.6, color=colors[m], label=labels[m])
        ax.set_xticks(sorted(met.h.unique()))
        ax.set_xlabel("Forecast horizon (weeks)")
        ax.set_title(f"({'abc'[j]}) {ttl}", loc="left", fontweight="bold")
        ax.text(0.99, 0.02, note, transform=ax.transAxes, ha="right", va="bottom", color=MUTED, fontsize=6.5)
        ax.grid(color=GRID, lw=0.6)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    save(fig, "fig5_forecast_skill")

    if not fc_p.exists():
        return
    fc = pd.read_csv(fc_p, parse_dates=["origin", "target"])
    fc = fc[fc.h == 2]
    fig, axes = city_grid(height=8.6, years=1)
    for i, city in enumerate(ORDER):
        ax = axes[i]
        p = fc[(fc.city == city) & (fc.method == ("PIML-anchored" if (fc.method == "PIML-anchored").any() else "PIML"))].sort_values("target")
        b = fc[(fc.city == city) & (fc.method == "GradientBoosting")].sort_values("target")
        if p.empty:
            ax.set_visible(False)
            continue
        ax.fill_between(p.target, p.q05.clip(lower=0.8), p.q95.clip(lower=0.8), color=BAND, lw=0)
        ax.plot(b.target, b.pred.clip(lower=0.8), color=ORANGE, lw=1.1, ls=(0, (4, 2)))
        ax.plot(p.target, p.pred.clip(lower=0.8), color=BLUE, lw=1.5)
        ax.scatter(p.target, p.y.clip(lower=0.8), s=7, color=INK, lw=0, zorder=4)
        ax.set_yscale("log")
        ax.grid(axis="y", color=GRID, lw=0.6)
        panel_title(ax, i, city)
    for ax in axes[:5]:
        ax.set_ylabel("weekly cases")
    handles = [plt.Line2D([], [], color=INK, marker="o", ls="", ms=3, label="Observed"),
               plt.Line2D([], [], color=BLUE, lw=1.6, label="Physics-informed (90% PI shaded)"),
               plt.Line2D([], [], color=ORANGE, lw=1.2, ls=(0, (4, 2)), label="Gradient boosting")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.975), h_pad=0.6)
    save(fig, "fig6_forecast_2024")


def climate_share(f):
    """Variance decomposition of log transmission potential (Table 4 of the paper):
    log R0_c(t) = log thermal(T_eff) + log m0_c + g_theta(x_c(t)) + u_c(t).
    Climate share = Var(log thermal + g_theta) / Var(log R0) per city."""
    import torch
    from model import aedes_traits
    tr = aedes_traits(torch.tensor(f.temp_effective.to_numpy(), dtype=torch.float32))
    gamma = 1 / 5.0
    thermal = (tr["a"] ** 2 * tr["b"] * tr["c"] / (tr["mu_v"] * gamma) * tr["pdr"] / (tr["pdr"] + tr["mu_v"]))
    f = f.assign(log_thermal=np.log(thermal.numpy()))
    rows = []
    for city, d in f.groupby("city"):
        clim = d.log_thermal + d.climate_log_effect
        total = clim + d.residual_log_transmission
        rows.append(dict(city=city, var_log_R0=total.var(),
                         share_thermal=d.log_thermal.var() / total.var(),
                         share_network=d.climate_log_effect.var() / total.var(),
                         share_climate=clim.var() / total.var(),
                         share_residual=d.residual_log_transmission.var() / total.var()))
    out = pd.DataFrame(rows).sort_values("share_climate", ascending=False)
    out.to_csv(C.RESULTS / "climate_share.csv", index=False)
    print(out.round(2).to_string(index=False))


def main():
    fitted = C.RESULTS / "fitted_all.csv"
    if fitted.exists():
        f = pd.read_csv(fitted, parse_dates=["date"])
        climate_share(f)
        fig_fit(f)
        fig_rt(f)
    else:
        print("skip fig2/fig4: run 03_fit_model.py --range all first")
    fig_climate()
    fig_forecast()


if __name__ == "__main__":
    main()

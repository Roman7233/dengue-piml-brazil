# Physics-informed machine learning for dengue transmission (Brazil, InfoDengue)

Code for the paper

> **A Physics-Informed Machine Learning Framework for Dengue Transmission: Integrating
> Epidemiological and Environmental Surveillance for Parameter Estimation and Risk Prediction**

* **Epidemiological surveillance:** weekly notified dengue cases per municipality (SINAN, via InfoDengue).
* **Environmental surveillance:** weekly temperature, humidity and rainfall per municipality
  (ERA5 reanalysis via Open-Meteo; InfoDengue's station climate is used as a fallback).
* **Physics:** a host SEIRS + *Aedes aegypti* SEI model whose mosquito traits depend on temperature,
  using the published thermal-response curves of Mordecai et al. 2017.
* **Machine learning:** a neural network learns how lagged climate drives mosquito density m(t),
  which has no reliable closed-form law. It is trained *through* the ODE solver, so every prediction
  obeys the transmission physics.

## Quick start

```bash
pip install -r requirements.txt

python 01_download_data.py          # dengue cases, 10 cities 2015-2024, InfoDengue API (~1 min)
python 01b_download_climate.py      # ERA5 temperature, humidity, rainfall per city (~1 min)
python 02_build_dataset.py          # -> data/processed/panel.csv
python 03_fit_model.py --range all  # parameter estimation on all seasons  (results/*_all.*)
python 03_fit_model.py --range train  # fit training seasons (<= 2022) for forecasting
python 04_forecast_evaluate.py      # rolling 1-4 week risk forecasts on 2023-2024 vs baselines
python 05_synthetic_recovery.py     # identifiability experiment on simulated data (runs in ./synthetic)
python 06_ablation_sensitivity.py   # ablation (no NN / no microclimate / no thermal / alpha=1) + rho-prior sensitivity
python 07_paper_figures.py          # publication figures (PDF + 300-dpi PNG) and climate_share.csv
```

Step 6 refits the model once per variant (7 variants, each as long as step 3). Finished variants are
skipped, so it can be split over several sessions with `--variants name1 name2 ...`.

Run the scripts from inside this folder. Edit cities, years, train/test split, climate variables,
lags and the risk threshold in `config.py`.

**Runtime (CPU, 10 cities).** About 2–3 s per epoch, so one 800-epoch fit takes 30–40 minutes.
Step 4 refits at every forecast origin (about 30 origins × 60 epochs): roughly 1–1.5 hours. For a quick trial use
`--epochs 100` and `--finetune 10 --every 12`.

## Model

Host (fractions of population N): `S_h → E_h → I_h → R_h → S_h` (waning cross-immunity ω, births/deaths μ_h)
Vector (fractions of mosquito population): `S_v → E_v → I_v`

```
T_eff = T̄_city + κ (T_outdoor − T̄_city) + δ          (indoor microclimate buffering)
λ_h = a(T_eff)·b(T_eff)·m(t)·I_v + import        λ_v = a(T_eff)·c(T_eff)·I_h
dS_h = μ_h(1−S_h) − λ_h S_h^α + ω R_h            dS_v = μ_v(1−S_v) − λ_v S_v
dE_h = λ_h S_h^α − (σ_h+μ_h) E_h                  dE_v = λ_v S_v − (PDR+μ_v) E_v
dI_h = σ_h E_h − (γ+μ_h) I_h                      dI_v = PDR E_v − μ_v I_v
dR_h = γ I_h − (ω+μ_h) R_h
log m(t) = log m0_city + NN(lagged climate, city climate) + u_city(t)
u_city(t): monthly random walk (slow changes not explained by climate: serotypes, control)
cases_week ~ NegBin( ρ_city · N · ∫_week σ_h E_h dt ,  k_city )
R_t = [a²·b·c·m / (μ_v·γ)] · [PDR/(PDR+μ_v)] · S_h^α · S_v
```

* Fixed physics: a, b, c, PDR, lifespan 1/μ_v from Mordecai et al. (2017) *PLoS NTD* 11:e0005568,
  1/σ_h = 5.9 d, 1/γ = 5 d. **Check the trait coefficients in `model.py` (`AEDES`) against Table 1
  of that paper before submission.**
* Estimated: reporting probability ρ, NB dispersion k, baseline mosquito density m0, import rate,
  immunity duration 1/ω, mixing exponent α, microclimate damping κ and indoor warming δ,
  random-walk knots, network weights, initial conditions.
* Priors (in `config.py`/`model.py`): ρ ~ logit-Normal(0.10, sd 0.75), k ~ logNormal(10, 1),
  1/ω around 2 years, δ ~ N(1.5, 1.5²), monthly random-walk steps ~ N(0, 0.15²), and a roughness
  penalty on the climate effect. ρ and the true attack rate trade off; the prior on ρ anchors the
  scale. Report a sensitivity analysis (for example RHO_PRIOR = 0.05 / 0.2, RW_SD = 0.08 / 0.3).
* Why κ, δ and α: with raw station temperatures, the published thermal curves switch transmission
  off every winter in the cooler cities and make it explode every summer (R_t 0 → 7 within weeks).
  Indoor buffering and heterogeneous mixing remove this artefact; on the 2015–2024 data they raised
  the fit correlation in Belo Horizonte from 0.32 to 0.98 and in Goiânia from 0.26 to 0.98.
* Solver: RK4, 2 sub-steps per week, inside PyTorch autograd.

## Outputs → paper sections

| Output | Use in paper |
|---|---|
| `results/params_all.csv` | Table: estimated ρ, k, m0, 1/ω, season effects per city |
| `figures/fit_all.png` | Fit of the model to 10 seasons |
| `figures/rt_all.png` | Mechanistic R_t vs InfoDengue's statistical R_t (external validation) |
| `figures/climate_response_all.png` | Learned climate → mosquito-density response |
| `figures/thermal_R0_curve.png` | Physics prior: temperature suitability (peak ≈ 29 °C) |
| `results/forecast_metrics.csv`, `figures/forecast_skill_by_horizon.png` | Risk prediction: MAE(log), 90% PI coverage, Brier, AUC vs baselines |
| `figures/forecast_h2_by_city.png` | 2-week-ahead forecasts on the 2023–2024 epidemics |
| `synthetic/results/synthetic_recovery.csv`, `recovery.png` | Identifiability: true vs recovered parameters |
| `results/ablation/ablation_summary.csv` | Ablation and prior-sensitivity table |
| `results/climate_share.csv` | Variance decomposition of transmission potential (climate vs residual) |
| `results/figures/paper/*.pdf` | Journal-quality Figures 2–6 |

## Notes on the data

* `casos` = notified cases by week of symptom onset, used as the observation. Recent weeks are
  incomplete because of reporting delay. InfoDengue's `casos_est` is a nowcast; you can swap it in
  for the last few weeks.
* InfoDengue's own climate comes from airport weather stations. Several stations reported only
  partial (night-time) data for whole years, e.g. Belo Horizonte and Goiânia 2016–2019, where the
  weekly "mean" equals the minimum. Step 2 flags weeks whose daily range is under 3 °C, and replaces
  station climate entirely with ERA5 when `01b_download_climate.py` has been run. Mention this in the
  Data section.
* The 2024 season was Brazil's largest dengue epidemic on record, which makes it a demanding
  out-of-sample test.
* A Pakistan extension: the same model can be run on Pakistan's province/national series from
  OpenDengue (opendengue.org) as a data-scarce transfer case.

## Testing without internet

```bash
PIML_WORKDIR=synthetic python tests/make_mock_infodengue.py   # fake InfoDengue files
PIML_WORKDIR=synthetic python 02_build_dataset.py
PIML_WORKDIR=synthetic python 03_fit_model.py --range train --epochs 50
PIML_WORKDIR=synthetic python 04_forecast_evaluate.py --finetune 5 --every 12
```

## Requirements and installation

Python 3.10 or newer. Install the dependencies with:

```bash
python -m pip install -r requirements.txt
```

On networks that inspect encrypted traffic (many campus and company networks), downloads may fail with
`CERTIFICATE_VERIFY_FAILED`; the `truststore` package in `requirements.txt` makes Python use the operating
system's certificate store and fixes this.

## Citation

If you use this code, please cite the paper (details to be added on publication) and this repository
(see `CITATION.cff`).

> Ullah R. A Physics-Informed Machine Learning Framework for Dengue Transmission in Brazil: Integrating
> Epidemiological and Climate Surveillance for Parameter Estimation and Risk Prediction. 2026.
> Code: https://github.com/Roman7233/dengue-piml-brazil

## License

MIT (see `LICENSE`). Data are not redistributed here: the scripts download them from InfoDengue and
Open-Meteo (ERA5), which have their own terms of use.

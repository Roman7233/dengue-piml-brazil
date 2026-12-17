"""Central configuration for the dengue physics-informed ML framework."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# All data/results live under WORKDIR. Set PIML_WORKDIR=synthetic to keep test runs separate.
WORKDIR = ROOT / os.environ.get("PIML_WORKDIR", ".")
RAW_DIR = WORKDIR / "data" / "raw"
PROCESSED = WORKDIR / "data" / "processed" / "panel.csv"
RESULTS = WORKDIR / "results"
FIGS = RESULTS / "figures"

# ---------------------------------------------------------------- data source
# InfoDengue public API (Fiocruz / FGV): weekly notified cases + climate per municipality
INFODENGUE_API = "https://info.dengue.mat.br/api/alertcity"
DISEASE = "dengue"
YEAR_START, YEAR_END = 2015, 2024

# IBGE geocodes of the study municipalities (edit freely)
CITIES = {
    3304557: "Rio de Janeiro",
    3550308: "Sao Paulo",
    3106200: "Belo Horizonte",
    2304400: "Fortaleza",
    2611606: "Recife",
    2927408: "Salvador",
    1302603: "Manaus",
    5300108: "Brasilia",
    5208707: "Goiania",
    4106902: "Curitiba",
}

# city-centre coordinates (lat, lon) for downloading ERA5 climate (01b_download_climate.py)
CITY_COORDS = {
    3304557: (-22.91, -43.17), 3550308: (-23.55, -46.63), 3106200: (-19.92, -43.94),
    2304400: (-3.73, -38.52), 2611606: (-8.05, -34.88), 2927408: (-12.97, -38.50),
    1302603: (-3.12, -60.02), 5300108: (-15.79, -47.88), 5208707: (-16.68, -49.25),
    4106902: (-25.43, -49.27),
}
CLIMATE_API = "https://archive-api.open-meteo.com/v1/archive"   # ERA5 reanalysis, free, no key

# ---------------------------------------------------------------- design
SEASON_START_WEEK = 41          # Brazilian dengue season runs epi-week 41 -> 40
TRAIN_END = "2022-10-01"        # train on seasons up to 2022; test on 2023 and 2024 seasons
CLIMATE_VARS = ["tempmed", "umidmed", "precip"]   # "precip" is used only if ERA5 climate was downloaded
LAGS = [0, 2, 4, 6, 8]          # weeks; mosquito abundance responds to lagged climate

# ---------------------------------------------------------------- model
STEPS_PER_WEEK = 2              # RK4 sub-steps per week
HIDDEN = 16
TEMP_SMOOTH_WEEKS = 3           # rolling mean of temperature used for mosquito traits
RHO_PRIOR = 0.10                # prior mean of reporting probability (symptomatic & notified)
RHO_PRIOR_SD = 0.75             # prior sd on logit scale
OMEGA_PRIOR_DAYS = 730          # prior mean duration of (cross-)immunity, days
RW_KNOT_WEEKS = 4               # spacing of the random-walk knots of residual transmission
RW_SD = 0.15                    # prior sd of the monthly change in residual log-transmission
EPOCHS = 800
LR = 0.03

# ---------------------------------------------------------------- risk / forecasting
HORIZONS = [1, 2, 3, 4]         # weeks ahead
ORIGIN_EVERY = 4                # forecast origin every N weeks in test period
FINETUNE_EPOCHS = 60
THRESH_PER100K = 10.0           # weekly incidence/100k defining a "high-risk" week

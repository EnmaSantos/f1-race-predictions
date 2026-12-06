# F1 Race Prediction Models

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EnmaSantos/f1-race-predictions/blob/main/f1_weekend_predictions.ipynb)

Colab-ready Formula 1 qualifying and race predictions using FastF1 timing data,
current-weekend practice pace, and rolling driver/team form.

The first notebook targets the **2026 Barcelona-Catalunya Grand Prix
(June 12-14, 2026)**. It automatically refreshes available sessions, so FP3,
qualifying, and race results are picked up after they are published.

## 2026 Season Review & Streamlit Website

See [`season-review/README.md`](season-review/README.md) for the complete 23-Grand-Prix 2026 season review (DuckDB SQL rankings, leave-one-GP-out checks, Red Bull vs. McLaren 485–484 fight, chronological top-10 backtest, standalone HTML report, and Streamlit web app):

- **Streamlit App:** `streamlit run season-review/app.py` (main file path for Streamlit Community Cloud: `season-review/app.py`)
- **Standalone HTML Report:** [`season-review/report/f1_2026_season_review.html`](season-review/report/f1_2026_season_review.html)
- **Full Pipeline CLI:** `cd season-review && python -m src.cli all`

## Notebook

Open `f1_weekend_predictions.ipynb` in VS Code, then:

1. Click **Select Kernel**.
2. Choose **Colab**.
3. Choose **New Colab Server** to select a GPU and High-RAM runtime.
4. Sign in with the Google account that owns the Colab Pro subscription.
5. Select the new server and run the notebook from top to bottom.

The official `Google.colab` VS Code extension is installed on this machine. A
Colab runtime is remote, so generated files live in the runtime until they are
downloaded or copied to Google Drive.

See [COLAB_SETUP.md](COLAB_SETUP.md) for detailed GPU selection, verification,
usage monitoring, and runtime shutdown instructions.

You can also open the notebook from GitHub in the Colab website after the
repository is pushed:

```text
https://colab.research.google.com/github/EnmaSantos/f1-race-predictions/blob/main/f1_weekend_predictions.ipynb
```

## What The Model Does

- Downloads 2026 session data with FastF1.
- Uses FP1, FP2, and FP3 when available.
- Gives more weight to FP2 for race pace and FP3 for qualifying pace.
- Builds rolling driver and constructor form without using future results.
- Trains separate random-forest models for qualifying and race position.
- Runs Monte Carlo simulations for win, podium, and top-10 probabilities.
- Uses actual qualifying order for the race model as soon as it is available.
- Exports predictions to `outputs/`.

This is a baseline forecasting model, not a betting model. Practice programs,
fuel loads, tyre choices, weather, penalties, and reliability introduce large
uncertainty.

## Local Setup

Colab installs dependencies in the notebook. For local execution:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## GitHub

The local repository uses `main`. After GitHub CLI authentication:

```powershell
gh auth login --web
gh repo create f1-race-predictions --private --source . --remote origin --push
```

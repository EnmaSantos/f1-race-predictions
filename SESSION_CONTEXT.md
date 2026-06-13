# Session Context And Handoff

This document preserves the useful context from the initial project session so
a new Codex or ChatGPT session can continue without reconstructing the setup.

## Original User Requests

Initial request:

> create a ipnyb file i also want to connect the colab extension since I have a
> pro account there, so i want to run the models from there, also create a repo
> out of this so I can keep track on the projhect locally and on github, my
> project is that I want to make predictions for the f1 races, I want to get the
> results of qualification and race of this weekend ranced, for this weekend we
> already have fp1 and fp2 so that might help a little bit

Follow-up request:

> make the this whole chat a file for context so I can continue on another
> session, commit that file into a .md

## Project Goal

Build an evolving Formula 1 forecasting project that predicts:

- qualifying finishing order;
- race finishing order;
- pole, win, podium, and top-10 probabilities;
- model accuracy after official results become available.

The first target is the 2026 Barcelona Grand Prix at
Barcelona-Catalunya, held June 12-14, 2026. At the time of the first complete
notebook run, FP1 and FP2 were available; FP3, qualifying, and race results were
not yet available.

## Repository And Branch

- GitHub: <https://github.com/EnmaSantos/f1-race-predictions>
- Visibility: private when created
- Local branch: `main`
- Remote: `origin`
- Local path:
  `C:\Users\u222766015\Documents\Codex\f1 prediction models`
- Initial implementation commit:
  `1c3f162 Build initial F1 weekend prediction notebook`
- Colab-link commit:
  `64c19bd Add direct Colab launch link`

Before this handoff file was added, local `main` and `origin/main` both pointed
to `64c19bd`.

## Main Files

- `f1_weekend_predictions.ipynb`: executable prediction workflow.
- `README.md`: setup, Colab, model, and repository instructions.
- `requirements.txt`: Python dependencies.
- `.gitignore`: ignores environments, FastF1 cache, notebook checkpoints, and
  generated prediction files.
- `outputs/.gitkeep`: preserves the output directory without committing
  generated CSV predictions.

## Colab And VS Code Setup

The official Google Colab VS Code extension was confirmed as installed:

- `google.colab@0.8.1`
- `ms-toolsai.jupyter@2025.9.1`

To run with the user's Colab Pro account:

1. Open `f1_weekend_predictions.ipynb` in VS Code.
2. Select the notebook kernel.
3. Choose `Colab`.
4. Choose `Auto Connect`.
5. Authenticate with the Google account that owns the Colab Pro subscription.
6. Run the notebook from top to bottom.

Direct Colab URL:

<https://colab.research.google.com/github/EnmaSantos/f1-race-predictions/blob/main/f1_weekend_predictions.ipynb>

The notebook installs its dependencies in the remote runtime. Colab storage is
temporary, so prediction CSVs should be downloaded or copied to Google Drive.

## Local Environment

Environment observed during setup:

- Windows PowerShell
- Python `3.14.5`
- Git `2.54.0.windows.1`
- GitHub CLI `2.93.0`
- GitHub account authenticated as `EnmaSantos`

A local `.venv` was created and ignored by Git. Dependencies were successfully
installed there, including:

- FastF1 `3.8.3`
- pandas `2.3.3`
- scikit-learn `1.9.0`
- NumPy `2.4.6`
- Matplotlib `3.11.0`
- seaborn `0.13.2`

## Notebook Design

The notebook:

1. Finds the 2026 Barcelona event dynamically through the FastF1 schedule.
2. Downloads completed 2026 sessions before the target round.
3. Loads available FP1, FP2, and FP3 lap data.
4. Creates practice qualifying and race-pace proxies.
5. Builds rolling driver and constructor form without using future rounds.
6. Trains separate random-forest regressors for qualifying and race position.
7. Uses grouped, leave-weekend-out validation.
8. Runs 10,000 Monte Carlo simulations.
9. Produces pole, win, podium, and top-10 probabilities.
10. Uses actual qualifying order for the race model once it is available.
11. Exports qualifying and race predictions as CSV files under `outputs/`.
12. Includes a backtest cell for comparison with official classifications.

### Practice Weighting

Qualifying proxy:

- FP1: 20%
- FP2: 35%
- FP3: 45%

Race proxy:

- FP1: 25%
- FP2: 60%
- FP3: 15%

Weights are renormalized when a session is unavailable. Sprint weekends can
legitimately lack FP2 or FP3, and the notebook skips those missing sessions.

### Model Choice

Random forests were chosen as an interpretable baseline. Only six completed
2026 rounds were available before Barcelona, so a large neural model would be
poorly justified and prone to overfitting.

## Verification Performed

The notebook was validated in three ways:

- valid notebook JSON;
- every non-magic Python code cell parsed successfully;
- full end-to-end execution against live FastF1 data completed successfully.

The live run used:

- six completed 2026 rounds;
- 132 training rows;
- Barcelona FP1 and FP2;
- 22 current drivers.

Validation results from that run:

- qualifying leave-weekend-out MAE: about `2.71` positions;
- race leave-weekend-out MAE: about `4.31` positions.

These errors are large enough that probabilities and uncertainty should remain
prominent. The exact predicted order should not be presented as certainty or
betting advice.

## First Barcelona Predictions

These predictions were generated from FP1, FP2, and prior 2026 form before FP3
or qualifying was available.

### Qualifying Leaders

| Rank | Driver | Pole probability |
| ---: | --- | ---: |
| 1 | Kimi Antonelli | 17.84% |
| 2 | George Russell | 17.20% |
| 3 | Oscar Piastri | 15.51% |
| 4 | Lando Norris | 15.21% |
| 5 | Max Verstappen | 11.64% |

### Race Leaders

| Rank | Driver | Win probability |
| ---: | --- | ---: |
| 1 | Kimi Antonelli | 26.34% |
| 2 | Lando Norris | 11.24% |
| 3 | Max Verstappen | 9.67% |
| 4 | Lewis Hamilton | 9.53% |
| 5 | Oscar Piastri | 7.32% |

Generated local CSVs were intentionally ignored by Git:

- `outputs/2026_barcelona_grand_prix_qualifying_predictions.csv`
- `outputs/2026_barcelona_grand_prix_race_predictions.csv`

Re-running the notebook should regenerate them and incorporate newly available
FP3, qualifying, or race data.

## Important Known Issues And Caveats

### Fix First: Lapped Finishers

The current `is_classified` helper recognizes `Finished` and statuses beginning
with `+`, but the live FastF1 results also returned `Lapped`. Those lapped
finishers are currently treated as DNFs when calculating rolling `dnf_rate`.

The next implementation session should update classification logic so statuses
such as `Lapped` are treated as classified finishes. After fixing this, rerun
the model and compare validation metrics and predictions.

### Practice Pace Is Noisy

Practice lap times do not reveal fuel load, engine mode, tyre plan, or complete
run program. FP1 was especially irregular because several regular drivers did
not participate. FP2 was therefore weighted more heavily for race pace.

### Current-Season Sample Is Small

Only six completed weekends were available before Barcelona. Future versions
should consider:

- prior-season data with regulation-era weighting;
- track similarity features;
- weather and track-temperature features;
- tyre compound and stint-length features;
- grid penalties;
- reliability and incident models;
- constructor upgrades;
- betting-market probabilities only if the project later targets calibration
  against markets.

### Prediction CSV Policy

`outputs/*` is ignored to avoid committing constantly changing generated files.
If reproducible snapshots are desired, add a separate versioned directory such
as `predictions/2026/round-07/pre-qualifying/` instead of removing the output
ignore broadly.

## Recommended Next Session

Start by reading this file, `README.md`, and the notebook. Then:

1. Check `git status --short --branch`.
2. Fix lapped-finisher classification.
3. Run the notebook after FP3 and save the pre-qualifying forecast.
4. Run it again after qualifying so the race model uses the official grid.
5. Run the backtest cells after qualifying and the race.
6. Record prediction timestamps and model versions for honest comparisons.
7. Add focused tests for status classification and no-future-data leakage.

Suggested opening prompt for the next session:

> Read `SESSION_CONTEXT.md`, `README.md`, and
> `f1_weekend_predictions.ipynb`. Continue the F1 prediction project from the
> documented state. First fix the lapped-finisher DNF bug, validate the
> notebook, and then refresh the Barcelona predictions with every session now
> available. Commit and push the changes.

## Session Timeline

1. Confirmed the starting directory was empty and not a Git repository.
2. Verified Git, GitHub CLI, VS Code, and Python availability.
3. Identified the target as the June 12-14, 2026 Barcelona Grand Prix.
4. Confirmed FP1 and FP2 were available at model-run time.
5. Confirmed the official Google Colab and Jupyter VS Code extensions.
6. Created the notebook, README, requirements, ignore rules, and output folder.
7. Installed dependencies into a local ignored virtual environment.
8. Executed the notebook end to end with live FastF1 data.
9. Generated and reviewed the first qualifying and race predictions.
10. Initialized Git and committed the project.
11. Authenticated GitHub CLI as `EnmaSantos`.
12. Created and pushed the private GitHub repository.
13. Added and pushed the direct Colab launch link.
14. Added this handoff document for future sessions.


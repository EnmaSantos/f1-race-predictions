# Formula 1 season review and race predictions

McLaren led Red Bull by **83 points** after Italy. Ten rounds later, Red Bull took third in the 2026 Constructors’ Championship by **one point**. This project traces the comeback and tests how much recent form helps predict a top-10 finish.

**[Open the interactive dashboard](https://enmasantos-f1-2026.streamlit.app/)** · [Methods and results](season-review/README.md) · [Run locally](#run-the-dashboard) · [Weekend notebook](#single-weekend-forecast)

[![Red Bull’s cumulative points relative to McLaren over 23 rounds. McLaren led by 83 after Italy. The teams tied in Austin and Qatar before Red Bull finished ahead 485 to 484.](docs/points-fight.png)](season-review/data/processed/constructors_fight_rb_mclaren.csv)

*Each bar shows Red Bull’s cumulative points minus McLaren’s after that weekend, including Sprints. Select the chart to inspect the underlying results.*

## Explore the season

- **Points fight** — Start at round 13, then follow the gap to Austin and Qatar. The teams entered Abu Dhabi tied at 456. Red Bull scored 29 points to McLaren’s 28.
- **Model** — Compare two forecasts for the same drivers. One uses grid position alone. The other adds the driver’s top-10 rate and the team’s Q1 gap over the previous three Grands Prix.
- **Data** — Download the standalone HTML report or inspect the [processed tables](season-review/data/processed/). The season covers 23 Grands Prix, six Sprints, 25 drivers and 11 constructors.

## Did recent form improve the forecast?

I trained both logistic regression models on earlier weekends and evaluated the next race, then advanced one round and repeated. Across **330 driver starts in rounds 9–23**, adding recent form reduced prediction error in **12 of 15 races**.

| Pre-race information | Mean Brier score |
| --- | ---: |
| Starting grid | 0.1570 |
| Starting grid and recent form | **0.1374** |

The Brier score measures the average squared difference between a predicted probability and the observed outcome. Lower is better. This comparison covers one season. [Inspect the race-by-race scores](season-review/data/processed/model_weekend_evaluation.csv) or [read the model code](season-review/src/modeling.py).

## Run the dashboard

From the repository root, use a Python virtual environment and the season review dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r season-review/requirements.txt
python -m streamlit run season-review/app.py
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`. The [season guide](season-review/README.md) documents the FastF1 inputs, DuckDB queries, ranking checks and report generation. To rebuild the analysis, run `python -m src.cli all` inside `season-review/`.

## Single-weekend forecast

[Open the Barcelona notebook in Colab](https://colab.research.google.com/github/EnmaSantos/f1-race-predictions/blob/main/f1_weekend_predictions.ipynb) · [View the notebook on GitHub](f1_weekend_predictions.ipynb) · [Colab setup](COLAB_SETUP.md)

The separate Barcelona-Catalunya notebook uses practice pace and rolling form to forecast qualifying and race positions. Random forests estimate positions, then Monte Carlo simulations produce win, podium and top-10 probabilities. Qualifying order becomes an input once available. Fuel loads, penalties, weather and reliability can all shift the outcome.

Run the notebook from top to bottom in Colab, or install the root `requirements.txt` in a local notebook environment. Download generated files from `outputs/` before ending a remote runtime.

# 2026 Formula 1 Season Review

[Open the interactive season review](https://enmasantos-f1-2026.streamlit.app/)

A complete, reproducible end-to-end review of the 2026 Formula 1 World Championship across all **23 Grands Prix** (Australia through Abu Dhabi), **25 drivers**, **11 constructors**, and **6 Sprints** (**506 driver-weekend records**). The analysis uses **Python**, **DuckDB SQL**, **scikit-learn**, **SciPy**, **FastF1**, and **Plotly**.

[![Red Bull closed an 83-point gap to McLaren after Italy, tied twice and took third by one point in Abu Dhabi](../docs/points-fight.png)](data/processed/constructors_fight_rb_mclaren.csv)

*The bars show Red Bull’s cumulative lead or deficit after each Grand Prix, including Sprint points. Select the chart for the underlying data.*

---

## Key Verified Findings

1. **Car Pace Gains vs. Sunday Conversion:**
   **Aston Martin** closed the largest Q1 gap to the front (**+0.442 pp per 10 rounds**, dropping from `3.36%` in T1 to `2.36%` in T3; **23/23 Leave-One-GP-Out stability**), with **Fernando Alonso (+0.587)** and **Lance Stroll (+0.489)** improving in tandem (`+0.004 pp/10` teammate delta). Yet Aston Martin scored only **7 total points** (`0.00 pts/10` trend) because it started over `3.3%` off the lead. On Sundays, **Red Bull Racing** (#2 in Q1 closure at `+0.129 pp/10`) led the grid in GP points improvement (**+9.55 GP pts/10 rounds**, **23/23 LOO**).

2. **Closest Constructors' Fight (Red Bull Racing 485 vs. McLaren 484):**
   McLaren led by **83 points** after Round 13 (Italy), bolstered by a **+34 Sprint advantage** (`54` vs. `20` Sprint points). Red Bull answered with a **144-point R15–R19 surge** (kicked off by a `+33` Azerbaijan swing where McLaren scored `0`), tied McLaren in Austin (`355–355`) and Qatar (`456–456`), and clinched P3 in Abu Dhabi (`29` vs. `28`), outscoring McLaren **465–430 on Sundays**.

3. **Consistency & Pre-Race Predictive Value:**
   **Nico Hulkenberg** led numeric GP classification IQR (**1.50**, median P11, **23/23 LOO**) ahead of champion **Kimi Antonelli (2.00**, median P2), while **Lewis Hamilton** led Q1 pace IQR (**0.336 pp**, **21/23 LOO**). In chronological expanding-window backtesting across **Rounds 9–23** (330 starts), adding 3-GP prior driver top-10 rate and team Q1 gap beat the grid-only logistic regression baseline in **12 of 15 races** (`0.1374` vs. `0.1570` mean Brier, **`-0.0196`** improvement), with the largest error reduction in penalty-shuffled **Brazil (`-0.1120`)**.

---

## Repository Structure

```text
season-review/
├── app.py                                    # Interactive Streamlit website
├── pyproject.toml                            # Package & pytest configuration
├── requirements.txt                          # Python & Streamlit dependencies
├── dashboard.css                            # Responsive app presentation
├── data/
│   ├── raw/
│   │   ├── F1_2026_Driver_Weekend_Data.csv   # Baseline 506-row season dataset
│   │   ├── grid_notes_2026.json              # Official Formula1.com grid notes & 14 pit-lane starts
│   │   └── manifest.json                     # SHA-256 input checksums & ingestion metadata
│   ├── processed/                            # Exported SQL views, LOO checks, highlights, & backtest CSVs
│   └── season_2026.duckdb                    # Reproducible DuckDB database
├── sql/
│   ├── 01_schema_and_clean_views.sql         # Lap-time parsing, status flags, Q1 gap %, team windows
│   ├── 02_points_and_standings.sql           # GP vs Sprint standings & Red Bull vs McLaren fight
│   ├── 03_streaks_and_teammates.sql          # Rolling 5-GP stretches & within-pair teammate deltas
│   └── 04_rankings_and_opportunities.sql     # Tie-aware IQR consistency, grid gains by band, missed T10s
├── src/
│   ├── analytics.py                          # Theil-Sen slopes, LOO robustness checks, & 4 highlights
│   ├── charts.py                             # Shared Plotly figure builders (HTML report & Streamlit)
│   ├── cli.py                                # Unified CLI entrypoint
│   ├── config.py                             # Thresholds, team palette, official totals, incident causes
│   ├── fastf1_loader.py                      # Adapted Barcelona notebook FastF1 session/schedule loader
│   ├── ingest.py                             # DuckDB ingestion, SQL execution, & integrity validation
│   ├── modeling.py                           # Chronological R9-R23 logistic regression backtest
│   ├── refresh.py                            # Rebuilds CSV + grid notes from FastF1 & Formula1.com
│   └── report.py                             # Generates standalone interactive Plotly HTML report
├── report/                                   # Generated offline HTML report
└── tests/                                    # Pytest validation & Streamlit AppTest suite
```

---

## Reproducible Commands

Run the interactive dashboard from the repository root.

```bash
.venv/bin/streamlit run season-review/app.py
```

Run the data pipeline from `season-review/`.

```bash
# Run full pipeline (ingest CSV -> DuckDB SQL -> analytics & LOO -> modeling -> HTML report)
../.venv/bin/python -m src.cli all

# Verify live Formula1.com + FastF1 schedule parity against the baseline CSV (0 diffs)
../.venv/bin/python -m src.cli refresh

# Rebuild and overwrite raw CSV + grid notes from live sources
../.venv/bin/python -m src.cli refresh --write

# Run the automated test suite
../.venv/bin/pytest -q
```

---

## Known Limitations

- **Q1 Pace Confounders:** Q1 gaps reflect single-session pace without adjustments for fuel loads, track evolution, weather transitions, or traffic.
- **Numeric Classifications with DNF:** Ten entries carry a numeric position alongside `DNF` status (e.g., Barcelona Leclerc P15 DNF). SQL views distinguish `is_classified` from `took_flag`.
- **Strategy Scope:** Tyre compound and pit-stop stint counts (OpenF1 optional extension) are outside the core pipeline.
- **Backtest Sample Size:** Chronological evaluation spans 15 weekends (330 starts) using linear-log-odds models without mechanical reliability covariates.

# 2026 Formula 1 Season Review

**Who got faster, who delivered consistently, and when did the championship change?**

A complete, reproducible end-to-end review of the 2026 Formula 1 World Championship across all **23 Grands Prix** (Australia through Abu Dhabi), **25 drivers**, **11 constructors**, and **6 Sprints** (**506 driver-weekend records**). Built for the NYTKM Entry-Level Data Scientist portfolio using **Python**, **DuckDB SQL**, **scikit-learn**, **SciPy**, **FastF1**, and **Plotly**.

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
├── .streamlit/config.toml                    # Streamlit theme configuration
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
├── report/
│   └── f1_2026_season_review.html            # Self-contained shareable interactive HTML report
└── tests/                                    # Pytest validation & Streamlit AppTest suite
```

---

## Reproducible Commands

From `season-review/` using the repository virtual environment:

```bash
# Launch the interactive Streamlit website locally
../.venv/bin/streamlit run app.py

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

## 90-Second Interview Walkthrough (NYTKM)

> **"One of the clearest stories in our 2026 Formula 1 review is why qualifying speed alone didn't predict Sunday success—and how Red Bull beat McLaren for third by a single point, 485 to 484."**
>
> **How we measured it:** We ingested all 506 driver-weekend records across 23 Grands Prix and 6 Sprints into DuckDB, verified every team and driver total against published standings, and kept Sprint and Grand Prix points separate. To measure qualifying improvement without letting wet sessions or single outliers skew the slope—like Oliver Bearman's +14.1% lap in Las Vegas—we calculated each car's Q1 percentage gap to the round's fastest lap and fit Theil-Sen median slopes per ten rounds, requiring at least 15 races across all three calendar thirds.
>
> **What we found:** Aston Martin actually closed the biggest Q1 gap (+0.44 percentage points per ten rounds), with both Alonso and Stroll improving together—proving it was a car gain. Yet they scored just 7 points all season because they started more than 3.3% off the front. Meanwhile, McLaren built an 83-point lead over Red Bull through Italy largely on Sprints (winning Sprint points 54 to 20). Red Bull responded with a 144-point five-race surge from Baku to Mexico and outscored McLaren 465 to 430 on Sundays to clinch third by one point in Abu Dhabi.
>
> **Why we trust the result:** First, we ran a 23-iteration leave-one-GP-out check—every headline winner held first place in 23 of 23 runs (21 of 23 for Q1 consistency). Second, in a strict chronological backtest across the final 15 races, adding three-race driver and team form to starting grid beat a grid-only logistic regression in 12 of 15 weekends, cutting mean Brier score from 0.1570 to 0.1374—most dramatically in penalty-shuffled Brazil (-0.1120).

---

## Known Limitations

- **Q1 Pace Confounders:** Q1 gaps reflect single-session pace without adjustments for fuel loads, track evolution, weather transitions, or traffic.
- **Numeric Classifications with DNF:** Ten entries carry a numeric position alongside `DNF` status (e.g., Barcelona Leclerc P15 DNF). SQL views distinguish `is_classified` from `took_flag`.
- **Strategy Scope:** Tyre compound and pit-stop stint counts (OpenF1 optional extension) are outside the core pipeline.
- **Backtest Sample Size:** Chronological evaluation spans 15 weekends (330 starts) using linear-log-odds models without mechanical reliability covariates.

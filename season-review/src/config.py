"""Shared configuration, paths, constants, and F1 2026 metadata."""

from __future__ import annotations

from pathlib import Path

SEASON_YEAR = 2026
TOTAL_ROUNDS = 23
EXPECTED_ROWS = 506
EXPECTED_DRIVERS = 25
EXPECTED_TEAMS = 11
EXPECTED_SPRINT_ROWS = 132
EXPECTED_SPRINT_ROUNDS = 6

# Pre-registered coverage thresholds from the season review design
MIN_IMPROVEMENT_ROUNDS = 15
MIN_CONSISTENCY_OBSERVATIONS = 12
MODEL_INITIAL_TRAIN_ROUNDS = 8
MODEL_ROLLING_WINDOW = 3

# Calendar split into balanced thirds across 23 rounds: R1-8 (8), R9-16 (8), R17-23 (7)
CALENDAR_THIRDS: tuple[tuple[str, int, int], ...] = (
    ("T1 (R1-R8)", 1, 8),
    ("T2 (R9-R16)", 9, 16),
    ("T3 (R17-R23)", 17, 23),
)

PACKAGE_DIR = Path(__file__).resolve().parent
SEASON_REVIEW_DIR = PACKAGE_DIR.parent
REPO_ROOT = SEASON_REVIEW_DIR.parent
DATA_DIR = SEASON_REVIEW_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SQL_DIR = SEASON_REVIEW_DIR / "sql"
REPORT_DIR = SEASON_REVIEW_DIR / "report"
CACHE_DIR = REPO_ROOT / ".cache" / "fastf1"

RAW_CSV_PATH = RAW_DATA_DIR / "F1_2026_Driver_Weekend_Data.csv"
GRID_NOTES_PATH = RAW_DATA_DIR / "grid_notes_2026.json"
MANIFEST_PATH = RAW_DATA_DIR / "manifest.json"
DUCKDB_PATH = DATA_DIR / "season_2026.duckdb"
REPORT_HTML_PATH = REPORT_DIR / "f1_2026_season_review.html"

# Official 2026 Constructors Championship points published on formula1.com
OFFICIAL_TEAM_TOTALS: dict[str, int] = {
    "Mercedes": 736,
    "Ferrari": 545,
    "Red Bull Racing": 485,
    "McLaren": 484,
    "Racing Bulls": 116,
    "Alpine": 89,
    "Haas F1 Team": 32,
    "Audi": 29,
    "Williams": 16,
    "Aston Martin": 7,
    "Cadillac": 0,
}

# Official 2026 Drivers Championship points published on formula1.com
OFFICIAL_DRIVER_TOTALS: dict[str, int] = {
    "Kimi Antonelli": 442,
    "Max Verstappen": 341,
    "George Russell": 294,
    "Lando Norris": 284,
    "Lewis Hamilton": 283,
    "Charles Leclerc": 262,
    "Oscar Piastri": 200,
    "Isack Hadjar": 130,
    "Liam Lawson": 91,
    "Pierre Gasly": 54,
    "Arvid Lindblad": 38,
    "Franco Colapinto": 35,
    "Oliver Bearman": 24,
    "Gabriel Bortoleto": 15,
    "Nico Hulkenberg": 14,
    "Carlos Sainz": 11,
    "Esteban Ocon": 7,
    "Fernando Alonso": 7,
    "Alexander Albon": 5,
    "Ryo Hirakawa": 1,
    "Yuki Tsunoda": 1,
    "Lance Stroll": 0,
    "Rafael Camara": 0,
    "Sergio Perez": 0,
    "Valtteri Bottas": 0,
}

TEAM_COLORS: dict[str, str] = {
    "Mercedes": "#00A19B",
    "Ferrari": "#DC0000",
    "Red Bull Racing": "#1E3A8A",
    "McLaren": "#FF8000",
    "Racing Bulls": "#4F46E5",
    "Alpine": "#EC4899",
    "Haas F1 Team": "#6B7280",
    "Audi": "#B91C1C",
    "Williams": "#0284C7",
    "Aston Martin": "#047857",
    "Cadillac": "#374151",
}

# Documented causes verified from FIA / Formula1.com / OpenF1 race control for key incidents
VERIFIED_INCIDENT_CAUSES: dict[tuple[int, str], str] = {
    (1, "Oscar Piastri"): "DNS — crashed on reconnaissance lap on way to grid",
    (1, "Nico Hulkenberg"): "DNS — failed to take the start from P11 grid",
    (1, "Isack Hadjar"): "DNF (Lap 10) — early retirement from P3 grid",
    (2, "Oscar Piastri"): "DNS — power unit electrical failure before start",
    (2, "Lando Norris"): "DNS — pre-race car failure before start (McLaren double DNS)",
    (4, "Isack Hadjar"): "Qualifying DQ (floorboard 2mm out of compliance) -> Pit-lane start -> DNF",
    (5, "George Russell"): "DNF (Lap 29) — battery failure while leading teammate Antonelli",
    (5, "Lando Norris"): "DNF (Lap 38) — gearbox failure from P3 grid",
    (5, "Arvid Lindblad"): "DNS — failed to start from P9 grid",
    (6, "Max Verstappen"): "DNF (Lap 0) — power unit response failure on start/formation lap from P2",
    (6, "Charles Leclerc"): "DNF (Lap 64) — late retirement from P4 grid",
    (6, "Lando Norris"): "DNF (Lap 43) — retirement from P8 grid",
    (7, "Kimi Antonelli"): "DNF (Lap 61, classified P16) — late retirement from P3 grid",
    (7, "Charles Leclerc"): "DNF (Lap 62, classified P15) — late retirement from P10 grid",
    (9, "Max Verstappen"): "DNF (Lap 46, classified P20) — crash caused by rear-wing/DRS failure",
    (10, "George Russell"): "DNF (Lap 0) — Turn 6 Lap 1 collision with Hamilton after start battery deficit",
    (11, "Oscar Piastri"): "DNF (Lap 55) — gearbox failure while running in podium contention",
    (12, "Max Verstappen"): "DNF (Lap 0) — Lap 1 crash at Luyendykbocht on damp patch (triggered Red Flag)",
    (15, "Lando Norris"): "DNF (Lap 1) — Turn 1 collision involving Alpine cars (Gasly & Colapinto)",
    (15, "Oscar Piastri"): "P13 (classified) — double lock-up into Turn 1 run-off after SC restart while P2",
    (16, "George Russell"): "DNF (Lap 49, classified P20) — late power unit failure from podium contention",
    (17, "Isack Hadjar"): "Qualifying RT / gearbox & PU changes -> Pit-lane start -> recovered to P10",
    (19, "Liam Lawson"): "Qualifying DQ (MGU-K minimum power breach) -> Pit-lane start -> recovered to P7",
    (21, "Arvid Lindblad"): "DNF (Lap 19) — crash/spin behind Safety Car on cold tyres from P5 grid",
    (22, "Arvid Lindblad"): "DNF (Lap 12) — Lap 1 wheel-to-wheel collision damage with teammate Lawson",
    (23, "Arvid Lindblad"): "DNF (Lap 0) — Turn 6 Lap 1 collision involving Gasly (5s penalty to Gasly)",
}

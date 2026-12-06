"""FastF1 session-loading utilities adapted from the Barcelona 2026 notebook."""

from __future__ import annotations

import builtins
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import fastf1
import pandas as pd

from .config import CACHE_DIR, SEASON_YEAR

_SESSION_CACHE: dict[tuple[int, int, str, bool], Any] = {}


@contextmanager
def _non_interactive_input() -> Iterator[None]:
    """Prevent FastF1 transport authentication from hanging on stdin in CLI runs."""
    original_input = builtins.input

    def _fail_input(_prompt: str = "") -> str:
        raise EOFError("Non-interactive session: F1 account prompt suppressed.")

    builtins.input = _fail_input
    try:
        yield
    finally:
        builtins.input = original_input


def configure_fastf1(cache_dir: Path = CACHE_DIR) -> None:
    """Configure FastF1 disk caching cleanly across FastF1 3.8+ / 3.10+."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(fastf1.Cache, "configure"):
        fastf1.Cache.configure(cache_dir=str(cache_dir))
    else:
        fastf1.Cache.enable_cache(str(cache_dir))
    fastf1.set_log_level("WARNING")


def get_season_schedule(year: int = SEASON_YEAR, cache_dir: Path = CACHE_DIR) -> pd.DataFrame:
    """Fetch the official event schedule for the season (excluding testing)."""
    configure_fastf1(cache_dir)
    schedule = fastf1.get_event_schedule(year, include_testing=False)
    return schedule.reset_index(drop=True)


def load_session(
    round_number: int,
    session_code: str,
    with_laps: bool = False,
    year: int = SEASON_YEAR,
    cache_dir: Path = CACHE_DIR,
) -> Any:
    """Load and cache one FastF1 session without blocking on F1 account prompts."""
    key = (int(year), int(round_number), session_code, bool(with_laps))
    if key in _SESSION_CACHE:
        return _SESSION_CACHE[key]

    configure_fastf1(cache_dir)
    with _non_interactive_input():
        session = fastf1.get_session(int(year), int(round_number), session_code)
        session.load(
            laps=with_laps,
            telemetry=False,
            weather=False,
            messages=False,
        )
    if with_laps and session.laps.empty:
        raise ValueError(f"No laps available for round {round_number} {session_code}")
    if session.results.empty:
        raise ValueError(f"No results available for round {round_number} {session_code}")

    _SESSION_CACHE[key] = session
    return session


def try_load_session(
    round_number: int,
    session_code: str,
    with_laps: bool = False,
    year: int = SEASON_YEAR,
    cache_dir: Path = CACHE_DIR,
) -> Any | None:
    """Safely attempt to load a FastF1 session, returning None when unavailable."""
    try:
        return load_session(
            round_number=round_number,
            session_code=session_code,
            with_laps=with_laps,
            year=year,
            cache_dir=cache_dir,
        )
    except Exception:
        return None


def is_classified_status(status: object) -> bool:
    """Determine classified race finish, fixing the Barcelona notebook's Lapped gap."""
    text = str(status).strip().lower()
    return text == "finished" or text.startswith("+") or "lapped" in text


def result_table(session: Any, prefix: str) -> pd.DataFrame:
    """Extract normalized driver result rows from a FastF1 session."""
    results = session.results.copy().reset_index(drop=True)
    status = results["Status"].astype(str) if "Status" in results else pd.Series("", index=results.index)
    out = pd.DataFrame(
        {
            "driver_code": results["Abbreviation"].astype(str),
            "driver": results["FullName"].astype(str),
            "team": results["TeamName"].astype(str),
            f"{prefix}_position": pd.to_numeric(results["Position"], errors="coerce"),
            f"{prefix}_status": status,
            f"{prefix}_classified": status.map(is_classified_status),
        }
    )
    return out[out["driver_code"].ne("") & out["driver_code"].ne("nan")].drop_duplicates("driver_code")

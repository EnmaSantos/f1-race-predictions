"""Reproducible season dataset refresh combining FastF1 schedule and Formula1.com results."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

from bs4 import BeautifulSoup
import pandas as pd
import requests

from .config import (
    GRID_NOTES_PATH,
    RAW_CSV_PATH,
    SEASON_YEAR,
)
from .fastf1_loader import get_season_schedule

BASE_URL = "https://www.formula1.com"
USER_AGENT = "Mozilla/5.0 (compatible; F1-2026-Season-Review/1.0)"
EXPECTED_COLUMNS = [
    "season",
    "round",
    "race_date",
    "grand_prix",
    "driver_number",
    "driver_code",
    "driver",
    "team",
    "qualifying_position",
    "q1",
    "q2",
    "q3",
    "grid_position",
    "race_classification",
    "race_laps",
    "race_time_gap_or_status",
    "race_points",
    "sprint_classification",
    "sprint_points",
    "race_source",
    "qualifying_source",
    "grid_source",
    "sprint_source",
]

# Official starting-grid note phrases identifying pit-lane starters per round
_PIT_LANE_RE = re.compile(
    r"([A-Z][a-zA-Z\s,and]+?)\s+required to start from (?:the )?pit lane|"
    r"([A-Z][a-zA-Z]+)\s+granted\s+permiss\w*\s+to\s+race[^.]*\.\s*Required to start from (?:the )?pit lane|"
    r"([A-Z][a-zA-Z]+)\s+was handed[^.]*?\.\s*(?:He|She) starts from the pit lane",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RoundMeta:
    round_number: int
    race_id: str
    slug: str
    grand_prix: str
    race_date: str


def _session() -> requests.Session:
    sess = requests.Session()
    sess.headers.update({"User-Agent": USER_AGENT})
    return sess


def parse_driver_cell(cell_text: str) -> tuple[str, str]:
    """Split 'Kimi Antonelli ANT' into ('Kimi Antonelli', 'ANT')."""
    tokens = cell_text.strip().split()
    if len(tokens) >= 2 and tokens[-1].isupper() and len(tokens[-1]) == 3:
        return " ".join(tokens[:-1]), tokens[-1]
    return cell_text.strip(), ""


def parse_html_table(html: str) -> list[dict[str, str]]:
    """Parse the primary results table from a Formula1.com results page."""
    soup = BeautifulSoup(html, "lxml")
    table = soup.find("table")
    if table is None:
        return []
    rows = table.find_all("tr")
    if len(rows) < 2:
        return []
    headers = [th.get_text(" ", strip=True) for th in rows[0].find_all(["th", "td"])]
    parsed: list[dict[str, str]] = []
    for tr in rows[1:]:
        vals = [td.get_text(" ", strip=True) for td in tr.find_all(["th", "td"])]
        if len(vals) == len(headers):
            parsed.append(dict(zip(headers, vals)))
    return parsed


def extract_grid_note(html: str) -> str:
    """Extract the official starting-grid footnote ('Note - ...') from HTML."""
    soup = BeautifulSoup(html, "lxml")
    candidates: list[str] = []
    for tag in soup.find_all(["p", "div"]):
        txt = tag.get_text(" ", strip=True)
        if txt.startswith(("Note -", "Note:")) and len(txt) < 2000:
            candidates.append(txt)
    return max(candidates, key=len) if candidates else ""


def extract_pit_lane_surnames(note: str) -> list[str]:
    """Extract driver surnames explicitly flagged as pit-lane starters in a grid note."""
    if not note:
        return []
    surnames: list[str] = []
    for match in _PIT_LANE_RE.finditer(note):
        subject = (match.group(1) or match.group(2) or match.group(3) or "").strip()
        # Strip leading sentence fragments before driver names
        if "." in subject:
            subject = subject.split(".")[-1].strip()
        parts = re.split(r"\s*,\s*|\s+and\s+", subject)
        for part in parts:
            cleaned = part.strip()
            if cleaned:
                surnames.append(cleaned.split()[-1])
    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for s in surnames:
        if s not in seen:
            seen.add(s)
            unique.append(s)
    return unique


def discover_season_rounds(
    year: int = SEASON_YEAR,
    sess: requests.Session | None = None,
) -> list[RoundMeta]:
    """Discover completed rounds via Formula1.com season index aligned with FastF1 schedule."""
    client = sess or _session()
    schedule = get_season_schedule(year)
    date_by_round = {
        int(row["RoundNumber"]): pd.Timestamp(row["EventDate"]).strftime("%Y-%m-%d")
        for _, row in schedule.iterrows()
    }

    resp = client.get(f"{BASE_URL}/en/results/{year}/races", timeout=20)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "lxml")

    rounds: list[RoundMeta] = []
    seen_paths: set[str] = set()
    for a in soup.find_all("a", href=True):
        m = re.match(rf"^/en/results/{year}/races/(\d+)/([^/]+)/race-result$", a["href"])
        if not m:
            continue
        race_id, slug = m.group(1), m.group(2)
        key = f"{race_id}/{slug}"
        if key in seen_paths:
            continue
        seen_paths.add(key)
        rnd = len(rounds) + 1
        # Extract trailing visible GP name inside the anchor (skipping flag SVG/text)
        text_parts = [t.strip() for t in a.find_all(string=True) if t.strip()]
        gp_label = text_parts[-1] if text_parts else slug.replace("-", " ").title()
        rounds.append(
            RoundMeta(
                round_number=rnd,
                race_id=race_id,
                slug=slug,
                grand_prix=gp_label,
                race_date=date_by_round.get(rnd, ""),
            )
        )
    return rounds


def _fetch_if_exists(client: requests.Session, url: str) -> str | None:
    resp = client.get(url, timeout=20)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return resp.text


def _fetch_round_bundle(meta: RoundMeta, year: int = SEASON_YEAR) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch all official weekend tables for one Grand Prix round."""
    client = _session()
    prefix = f"{BASE_URL}/en/results/{year}/races/{meta.race_id}/{meta.slug}"
    race_url = f"{prefix}/race-result"
    qual_url = f"{prefix}/qualifying"
    grid_url = f"{prefix}/starting-grid"
    sprint_url = f"{prefix}/sprint-results"

    race_html = client.get(race_url, timeout=20)
    race_html.raise_for_status()
    qual_html = client.get(qual_url, timeout=20)
    qual_html.raise_for_status()
    grid_html = client.get(grid_url, timeout=20)
    grid_html.raise_for_status()
    has_sprint_link = f"/en/results/{year}/races/{meta.race_id}/{meta.slug}/sprint-results" in race_html.text
    sprint_html = _fetch_if_exists(client, sprint_url) if has_sprint_link else None

    race_rows = parse_html_table(race_html.text)
    qual_rows = parse_html_table(qual_html.text)
    grid_rows = parse_html_table(grid_html.text)
    sprint_rows = parse_html_table(sprint_html) if sprint_html else []
    has_sprint = len(sprint_rows) > 0

    grid_note = extract_grid_note(grid_html.text)
    pit_surnames = extract_pit_lane_surnames(grid_note)

    qual_by_no = {r["No."]: r for r in qual_rows if "No." in r}
    grid_by_no = {r["No."]: r for r in grid_rows if "No." in r}
    sprint_by_no = {r["No."]: r for r in sprint_rows if "No." in r}

    weekend_rows: list[dict[str, Any]] = []
    pit_lane_drivers: list[str] = []

    for r in race_rows:
        no = r["No."]
        driver_name, driver_code = parse_driver_cell(r["Driver"])
        surname = driver_name.split()[-1] if driver_name else ""
        if surname in pit_surnames:
            pit_lane_drivers.append(driver_name)

        q = qual_by_no.get(no, {})
        g = grid_by_no.get(no, {})
        s = sprint_by_no.get(no, {})

        weekend_rows.append(
            {
                "season": year,
                "round": meta.round_number,
                "race_date": meta.race_date,
                "grand_prix": meta.grand_prix,
                "driver_number": no,
                "driver_code": driver_code,
                "driver": driver_name,
                "team": r["Team"],
                "qualifying_position": q.get("Pos.", ""),
                "q1": q.get("Q1", ""),
                "q2": q.get("Q2", ""),
                "q3": q.get("Q3", ""),
                "grid_position": g.get("Pos.", ""),
                "race_classification": r.get("Pos.", ""),
                "race_laps": r.get("Laps", ""),
                "race_time_gap_or_status": r.get("Time / Retired", ""),
                "race_points": r.get("Pts.", ""),
                "sprint_classification": s.get("Pos.", "") if has_sprint else "",
                "sprint_points": s.get("Pts.", "") if has_sprint else "",
                "race_source": race_url,
                "qualifying_source": qual_url,
                "grid_source": grid_url,
                "sprint_source": sprint_url if has_sprint else "",
            }
        )

    note_record = {
        "round": meta.round_number,
        "grand_prix": meta.grand_prix,
        "grid_source": grid_url,
        "note": grid_note,
        "pit_lane_start_drivers": pit_lane_drivers,
    }
    return weekend_rows, note_record


def refresh_season_dataset(
    year: int = SEASON_YEAR,
    csv_path: Path = RAW_CSV_PATH,
    notes_path: Path = GRID_NOTES_PATH,
    write: bool = False,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Rebuild the 2026 driver-weekend CSV and grid notes from FastF1 + Formula1.com."""
    rounds = discover_season_rounds(year=year)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        bundles = list(pool.map(lambda m: _fetch_round_bundle(m, year=year), rounds))

    all_rows: list[dict[str, Any]] = []
    notes: list[dict[str, Any]] = []
    for w_rows, note_rec in sorted(bundles, key=lambda b: b[1]["round"]):
        all_rows.extend(w_rows)
        notes.append(note_rec)

    refreshed = pd.DataFrame(all_rows, columns=EXPECTED_COLUMNS)
    refreshed_str = refreshed.astype(str)

    diffs: list[dict[str, Any]] = []
    if csv_path.exists():
        existing = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        if len(existing) != len(refreshed_str):
            diffs.append({"type": "row_count", "existing": len(existing), "refreshed": len(refreshed_str)})
        else:
            key_cols = ["round", "driver_number"]
            merged = existing.merge(refreshed_str, on=key_cols, suffixes=("_old", "_new"), how="outer")
            for col in EXPECTED_COLUMNS:
                if col in key_cols:
                    continue
                mismatch = merged[merged[f"{col}_old"] != merged[f"{col}_new"]]
                for _, row in mismatch.iterrows():
                    diffs.append(
                        {
                            "round": row["round"],
                            "driver_number": row["driver_number"],
                            "column": col,
                            "existing": row[f"{col}_old"],
                            "refreshed": row[f"{col}_new"],
                        }
                    )

    if write:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        refreshed_str.to_csv(csv_path, index=False)
        notes_payload = {
            "season": year,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "rounds": notes,
        }
        notes_path.write_text(json.dumps(notes_payload, indent=2), encoding="utf-8")

    return {
        "season": year,
        "rounds_discovered": len(rounds),
        "rows_fetched": len(refreshed_str),
        "sprint_rounds": sum(1 for n in notes if any(r["round"] == n["round"] and r["sprint_source"] for r in all_rows)),
        "pit_lane_starts_detected": sum(len(n["pit_lane_start_drivers"]) for n in notes),
        "diffs_vs_existing": diffs,
        "written": write,
    }

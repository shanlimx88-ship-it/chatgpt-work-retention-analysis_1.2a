"""
data_loader.py
==============
Load, validate, and generate synthetic session data for Skill 1.2A.

The synthetic generator produces realistic user journeys with heterogeneous
state-progression speeds so that all five states and CHURN appear in the
output dataset.
"""
from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = [
    "user_id", "session_id", "session_date",
    "registration_date", "message_count",
    "session_duration_min", "tools_used", "plan_type",
]

VALID_PLANS = {"free", "pro", "enterprise"}

# ── Query templates for realistic query_text ──────────────────────────────
_QUERIES = [
    "Debug this Python function",
    "Write a professional email",
    "Analyse this dataset",
    "Explain machine learning concepts",
    "Refactor this class",
    "Create a marketing strategy",
    "Summarise this report",
    "Generate unit tests",
    "Help me brainstorm ideas",
    "Build a REST API",
    "Write a cover letter",
    "Visualise my data",
]

_TOOLS = [
    "code_interpreter", "python", "data_analysis",
    "browsing", "document_editor", "grammar_check",
    "github", "terminal", "",
]


class DataLoader:
    """Load and validate session-level data."""

    def __init__(self, config: dict) -> None:
        self.config = config
        self.date_format = config.get("data", {}).get("date_format", "%Y-%m-%d")

    def load(self, path: str | Path) -> pd.DataFrame:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {path}")

        logger.info("Loading data from %s …", path)
        df = pd.read_csv(path, low_memory=False)
        logger.info("Loaded %d rows × %d cols", len(df), len(df.columns))

        df = self._validate(df)
        df = self._parse_dates(df)
        df = self._coerce(df)
        df["day_since_reg"] = (df["session_date"] - df["registration_date"]).dt.days
        logger.info(
            "Clean data: %d sessions | %d users",
            len(df), df["user_id"].nunique(),
        )
        return df

    def _validate(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        return df

    def _parse_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in ("session_date", "registration_date"):
            df[col] = pd.to_datetime(df[col], format=self.date_format, errors="coerce")
            bad = df[col].isna().sum()
            if bad:
                logger.warning("%s: %d unparseable dates dropped", col, bad)
        return df.dropna(subset=["session_date", "registration_date"]).reset_index(drop=True)

    def _coerce(self, df: pd.DataFrame) -> pd.DataFrame:
        df["message_count"]       = pd.to_numeric(df["message_count"], errors="coerce").fillna(1).astype(int)
        df["session_duration_min"]= pd.to_numeric(df["session_duration_min"], errors="coerce").fillna(0.0)
        df["tools_used"]          = df["tools_used"].fillna("").astype(str)
        df["plan_type"]           = df["plan_type"].str.lower().str.strip()
        df.loc[~df["plan_type"].isin(VALID_PLANS), "plan_type"] = "free"
        return df.drop_duplicates(subset=["session_id"]).reset_index(drop=True)


# ── Synthetic data generator ───────────────────────────────────────────────

def generate_sample_data(
    n_users: int = 5_000,
    output_path: Optional[str | Path] = None,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a realistic synthetic dataset for state-transition analysis.

    User archetypes (with realistic proportions):
        power_user     (15%) — reach S4 within ~60 days
        habitual       (25%) — reach S2/S3, occasional churn
        activated_only (20%) — reach S1, never form a habit
        one_and_done   (20%) — S0 only, churn within 14 days
        slow_burner    (10%) — take 30+ days to activate
        explorer       (10%) — jump directly to S3 quickly
    """
    rng   = np.random.default_rng(random_seed)
    random.seed(random_seed)

    archetypes = {
        "power_user":     (0.15, 90,  True,  True,  True),
        "habitual":       (0.25, 60,  True,  True,  False),
        "activated_only": (0.20, 30,  True,  False, False),
        "one_and_done":   (0.20, 10,  False, False, False),
        "slow_burner":    (0.10, 45,  True,  False, False),
        "explorer":       (0.10, 50,  True,  True,  False),
    }

    plan_probs = {"free": 0.50, "pro": 0.35, "enterprise": 0.15}
    obs_start  = pd.Timestamp("2024-01-01")
    obs_end    = pd.Timestamp("2024-10-31")
    total_days = (obs_end - obs_start).days

    records = []
    sid      = 0

    for user_idx in range(n_users):
        uid = f"u_{user_idx:06d}"

        # Pick archetype
        archetype_name = rng.choice(
            list(archetypes.keys()),
            p=[v[0] for v in archetypes.values()],
        )
        _, active_days_span, does_hva, forms_habit, embeds = archetypes[archetype_name]

        plan = rng.choice(list(plan_probs.keys()), p=list(plan_probs.values()))

        # Registration date
        reg_offset = int(rng.integers(0, total_days - active_days_span - 10))
        reg_date   = obs_start + pd.Timedelta(days=reg_offset)

        # Build session days
        session_days = _make_session_days(
            rng, active_days_span, does_hva, forms_habit, embeds
        )

        for day_offset, is_hva, n_sess in session_days:
            sess_date = reg_date + pd.Timedelta(days=int(day_offset))
            if sess_date > obs_end:
                break

            for _ in range(n_sess):
                sid += 1

                # HVA sessions get higher message count and longer duration
                if is_hva:
                    msgs = int(rng.integers(5, 20))
                    dur  = float(rng.uniform(15, 45))
                    tool = random.choice(["code_interpreter", "python", "data_analysis", "github"])
                else:
                    msgs = int(rng.integers(1, 8))
                    dur  = float(rng.uniform(2, 20))
                    tool = random.choice(_TOOLS)

                records.append({
                    "user_id":             uid,
                    "session_id":          f"s_{sid:08d}",
                    "session_date":        sess_date.strftime("%Y-%m-%d"),
                    "registration_date":   reg_date.strftime("%Y-%m-%d"),
                    "message_count":       msgs,
                    "session_duration_min": round(dur, 1),
                    "tools_used":          tool,
                    "plan_type":           plan,
                    "query_text":          random.choice(_QUERIES),
                })

    df = pd.DataFrame(records)
    logger.info(
        "Generated %d sessions for %d users.", len(df), df["user_id"].nunique()
    )

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        logger.info("Saved to %s", output_path)

    return df


def _make_session_days(rng, span, does_hva, forms_habit, embeds):
    """
    Return list of (day_offset, is_hva, n_sessions) tuples for one user.
    """
    days = []

    # Day 0 always has a session
    days.append((0, does_hva, 1))

    if span <= 3:
        # One-and-done: 1-3 days only
        for d in rng.integers(1, 4, size=int(rng.integers(0, 3))):
            days.append((int(d), False, 1))
        return days

    # Active period: irregular cadence
    current_day = 1
    while current_day < span:
        # Gap between sessions: 1-4 days if habitual, 1-7 otherwise
        gap = int(rng.integers(1, 4 if forms_habit else 8))
        current_day += gap
        if current_day >= span:
            break

        is_hva    = does_hva and rng.random() < 0.4
        n_sessions = 1 if rng.random() < 0.7 else 2
        days.append((current_day, is_hva, n_sessions))

    # Embedded users get a long sustained tail
    if embeds:
        for extra_day in range(span, span + 60, int(rng.integers(1, 3))):
            days.append((extra_day, True, 1))

    return days

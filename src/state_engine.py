"""
state_engine.py
===============
Assigns lifecycle states (S0–S4, CHURN) to each user based on their
session history and computes a per-user state timeline.

Design decisions & fixes vs. the original spec
-----------------------------------------------
1. S2 "consecutive weeks" uses ISO calendar weeks (Mon–Sun).  A user must
   have ≥ s2_active_days_per_week distinct session days in each of
   s2_consecutive_weeks successive calendar weeks.  If any week in the
   run falls below the threshold the streak resets (not just breaks).

2. S3 adoption-rate proxy: fraction of sessions with message_count ≥
   s3_edit_proxy_min_turns, computed over the S2 qualifying window.
   This is an *observable proxy* for "rarely modifies AI output" because
   users who accept output tend to end conversations sooner, while users
   who iteratively edit have more back-and-forth turns.

3. S4 "≥ N surfaces" counts distinct non-empty tools_used values across
   the user's entire history.

4. CHURN is assigned when the gap from the user's last session to the
   observation end date exceeds churn_gap_days.  It is *not* a terminal
   absorbing state — a user can churn and re-engage (though re-engagement
   modelling is out of scope here).

5. State history preserves the first calendar date each state was entered,
   enabling time-to-transition calculations.

Public API
----------
StateEngine           : assign states and build timelines
UserStateRecord       : dataclass holding per-user state information
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

STATES = ["S0", "S1", "S2", "S3", "S4", "CHURN"]

# ── Data containers ────────────────────────────────────────────────────────

@dataclass
class UserStateRecord:
    user_id:          str
    plan_type:        str
    registration_date: pd.Timestamp
    last_session_date: pd.Timestamp
    # first date each state was entered (None = never reached)
    state_entry: Dict[str, Optional[pd.Timestamp]] = field(default_factory=dict)
    # ordered list of (state, entry_date) — allows jumps
    state_sequence: List[Tuple[str, pd.Timestamp]] = field(default_factory=list)
    # current state as of observation_end
    current_state: str = "S0"
    # raw metrics for transparency
    n_hva_sessions: int = 0
    adoption_rate:  float = 0.0
    n_surfaces:     int   = 0
    churned:        bool  = False


# ── StateEngine ────────────────────────────────────────────────────────────

class StateEngine:
    """
    Assign states to all users.

    Parameters
    ----------
    config : dict   — parsed config.yaml
    """

    def __init__(self, config: dict) -> None:
        sc = config.get("states", {})
        hc = config.get("hva",    {})
        ac = config.get("analysis", {})

        self.s0_window       = sc.get("s0_window_days",         7)
        self.s1_hva_min      = sc.get("s1_hva_min",             1)
        self.s2_weeks        = sc.get("s2_consecutive_weeks",   3)
        self.s2_days_pw      = sc.get("s2_active_days_per_week",3)
        self.s3_rate_thresh  = sc.get("s3_adoption_rate_threshold", 0.60)
        self.s3_turn_proxy   = sc.get("s3_edit_proxy_min_turns",    5)
        self.s4_min_surfaces = sc.get("s4_min_surfaces",        3)
        self.s4_sustained    = sc.get("s4_sustained_days",      60)
        self.churn_gap       = sc.get("churn_gap_days",         30)

        self.hva_triggers    = hc.get("triggers", [])
        self.obs_end_str     = ac.get("observation_end", "")
        self.min_stats_users = ac.get("min_users_for_stats", 20)

        logger.info(
            "StateEngine: S2=%d wks×%d days, S3 adoption>%.0f%%, "
            "S4 surfaces>=%d+%d days, churn>=%d days",
            self.s2_weeks, self.s2_days_pw,
            self.s3_rate_thresh * 100,
            self.s4_min_surfaces, self.s4_sustained,
            self.churn_gap,
        )

    # ── Public ────────────────────────────────────────────────────────────

    def fit(self, sessions_df: pd.DataFrame) -> List[UserStateRecord]:
        """
        Assign states to all users and return a list of UserStateRecord objects.

        Parameters
        ----------
        sessions_df : pd.DataFrame
            Output of DataLoader.load() — must contain
            user_id, session_date, registration_date,
            message_count, session_duration_min, tools_used, plan_type.
        """
        # Determine observation end
        if self.obs_end_str:
            obs_end = pd.Timestamp(self.obs_end_str)
        else:
            obs_end = sessions_df["session_date"].max()

        logger.info("Assigning states (obs_end=%s) …", obs_end.date())

        records: List[UserStateRecord] = []
        grouped = sessions_df.groupby("user_id")

        for user_id, user_sessions in grouped:
            rec = self._process_user(user_id, user_sessions, obs_end)
            records.append(rec)

        # Log state distribution
        counts = pd.Series([r.current_state for r in records]).value_counts()
        logger.info("State distribution (current):\n%s", counts.to_string())
        return records

    # ── Per-user processing ───────────────────────────────────────────────

    def _process_user(
        self,
        user_id: str,
        sessions: pd.DataFrame,
        obs_end: pd.Timestamp,
    ) -> UserStateRecord:

        sessions = sessions.sort_values("session_date").reset_index(drop=True)
        reg_date  = sessions["registration_date"].iloc[0]
        last_sess = sessions["session_date"].max()
        plan      = sessions["plan_type"].iloc[0]

        rec = UserStateRecord(
            user_id=user_id,
            plan_type=plan,
            registration_date=reg_date,
            last_session_date=last_sess,
            state_entry={s: None for s in STATES},
        )

        # ── S0: always entered at registration ────────────────────────────
        rec.state_entry["S0"]   = reg_date
        rec.state_sequence      = [("S0", reg_date)]

        # ── HVA flag per session ──────────────────────────────────────────
        sessions["is_hva"] = sessions.apply(
            lambda r: self._is_hva(r), axis=1
        )
        rec.n_hva_sessions = int(sessions["is_hva"].sum())

        # ── S1: first HVA session ─────────────────────────────────────────
        hva_sessions = sessions[sessions["is_hva"]]
        if len(hva_sessions) >= self.s1_hva_min:
            s1_date = hva_sessions["session_date"].iloc[0]
            rec.state_entry["S1"] = s1_date
            rec.state_sequence.append(("S1", s1_date))

        # ── S2: consecutive calendar weeks ────────────────────────────────
        s2_date = self._compute_s2_date(sessions)
        if s2_date is not None:
            rec.state_entry["S2"] = s2_date
            rec.state_sequence.append(("S2", s2_date))

            # ── S3: S2 + adoption rate ────────────────────────────────────
            # Adoption rate measured over the S2 qualifying window and beyond
            s2_window_sessions = sessions[sessions["session_date"] >= s2_date]
            n_total = len(s2_window_sessions)
            if n_total > 0:
                n_accepted = int(
                    (s2_window_sessions["message_count"] >= self.s3_turn_proxy).sum()
                )
                adoption_rate = n_accepted / n_total
            else:
                adoption_rate = 0.0
            rec.adoption_rate = round(adoption_rate, 3)

            if adoption_rate >= self.s3_rate_thresh:
                # S3 starts when both S2 criteria are met AND adoption crosses threshold
                s3_date = s2_date  # earliest possible is when S2 was first reached
                rec.state_entry["S3"] = s3_date
                rec.state_sequence.append(("S3", s3_date))

                # ── S4: S3 + surfaces + sustained ─────────────────────────
                surfaces = sessions[sessions["tools_used"].str.strip() != ""]["tools_used"].nunique()
                rec.n_surfaces = int(surfaces)

                if surfaces >= self.s4_min_surfaces:
                    # Check sustained: user must have sessions spanning ≥ s4_sustained_days
                    user_span = (last_sess - reg_date).days
                    if user_span >= self.s4_sustained:
                        s4_date = sessions[
                            sessions["session_date"]
                            >= (reg_date + pd.Timedelta(days=self.s4_sustained))
                        ]["session_date"].min()
                        if pd.notna(s4_date):
                            rec.state_entry["S4"] = s4_date
                            rec.state_sequence.append(("S4", s4_date))

        # ── CHURN ─────────────────────────────────────────────────────────
        gap_days = (obs_end - last_sess).days
        if gap_days >= self.churn_gap:
            rec.churned = True
            churn_date = last_sess + pd.Timedelta(days=self.churn_gap)
            rec.state_entry["CHURN"] = churn_date
            rec.state_sequence.append(("CHURN", churn_date))

        # ── Current state: highest reached state (excluding CHURN) ────────
        # if churned, append CHURN to current state string
        non_churn = [s for s, _ in rec.state_sequence if s != "CHURN"]
        rec.current_state = non_churn[-1] if non_churn else "S0"

        # Sort state_sequence by date
        rec.state_sequence.sort(key=lambda x: x[1])

        return rec

    # ── HVA detection ─────────────────────────────────────────────────────

    def _is_hva(self, row: pd.Series) -> bool:
        """Return True if this session row qualifies as a High-Value Action."""
        for trigger in self.hva_triggers:
            field = trigger["field"]
            op    = trigger["op"]
            val   = trigger.get("value")

            if field not in row.index:
                continue

            field_val = row[field]

            if op == ">=" and pd.notna(field_val) and float(field_val) >= float(val):
                return True
            elif op == "<=" and pd.notna(field_val) and float(field_val) <= float(val):
                return True
            elif op == "contains_any":
                values = trigger.get("values", [])
                if any(v in str(field_val) for v in values):
                    return True

        return False

    # ── S2 consecutive weeks ──────────────────────────────────────────────

    def _compute_s2_date(self, sessions: pd.DataFrame) -> Optional[pd.Timestamp]:
        """
        Return the first date on which the user has completed
        s2_consecutive_weeks calendar weeks each with ≥ s2_days_pw active days.

        Calendar week = ISO week (Mon–Sun).
        The returned date is the last day of the final qualifying week.

        Algorithm
        ---------
        1. Group session dates by (year, ISO week number).
        2. Compute distinct active days per week.
        3. Slide a window of width s2_consecutive_weeks across weeks.
        4. Return the last day of the window's final week if all weeks qualify.
        """
        sessions = sessions.copy()
        sessions["iso_year"]  = sessions["session_date"].dt.isocalendar().year
        sessions["iso_week"]  = sessions["session_date"].dt.isocalendar().week

        week_activity = (
            sessions.groupby(["iso_year", "iso_week"])["session_date"]
            .apply(lambda d: d.dt.date.nunique())
            .reset_index(name="active_days")
            .sort_values(["iso_year", "iso_week"])
        )

        if len(week_activity) < self.s2_weeks:
            return None

        # Slide window
        for i in range(len(week_activity) - self.s2_weeks + 1):
            window = week_activity.iloc[i: i + self.s2_weeks]

            # Check no gaps: weeks must be strictly consecutive
            # (a gap = an intervening week not in the data; that's allowed only
            #  if that week had 0 sessions and 0 < threshold, which fails anyway)
            if not self._weeks_are_consecutive(window):
                continue

            if (window["active_days"] >= self.s2_days_pw).all():
                # Return first day of the week AFTER the window end
                # (the date the user "completed" the S2 streak)
                last_yr, last_wk = (
                    window.iloc[-1]["iso_year"],
                    window.iloc[-1]["iso_week"],
                )
                qualifying_date = sessions[
                    (sessions["iso_year"] == last_yr)
                    & (sessions["iso_week"] == last_wk)
                ]["session_date"].max()
                return qualifying_date

        return None

    @staticmethod
    def _weeks_are_consecutive(week_df: pd.DataFrame) -> bool:
        """
        Return True if all (iso_year, iso_week) pairs in week_df are
        consecutive calendar weeks with no gaps.
        """
        rows = week_df[["iso_year", "iso_week"]].values.tolist()
        for idx in range(1, len(rows)):
            prev_y, prev_w = rows[idx - 1]
            curr_y, curr_w = rows[idx]
            # Normal case: same year, next week
            if curr_y == prev_y and curr_w == prev_w + 1:
                continue
            # Year boundary: prev week is 52 or 53, curr is week 1 of next year
            if curr_y == prev_y + 1 and curr_w == 1 and prev_w >= 52:
                continue
            return False
        return True

    # ── Export helpers ────────────────────────────────────────────────────

    @staticmethod
    def records_to_df(records: List[UserStateRecord]) -> pd.DataFrame:
        """Convert list of UserStateRecord to a flat user-level DataFrame."""
        rows = []
        for r in records:
            row = {
                "user_id":            r.user_id,
                "plan_type":          r.plan_type,
                "registration_date":  r.registration_date,
                "last_session_date":  r.last_session_date,
                "current_state":      r.current_state,
                "churned":            r.churned,
                "n_hva_sessions":     r.n_hva_sessions,
                "adoption_rate":      r.adoption_rate,
                "n_surfaces":         r.n_surfaces,
            }
            for state in STATES:
                row[f"entered_{state}"] = r.state_entry.get(state)
            rows.append(row)
        return pd.DataFrame(rows)

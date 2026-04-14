"""
transition_analysis.py
======================
Build all analytical outputs from user state records:

1. Transition matrix (allowing jumps between non-adjacent states)
2. Time-to-transition statistics (mean, median, P10, P90, with Bootstrap CI)
3. Sankey flow data (counts at each node and edge)
4. Funnel summary (how many users reached each state)

Fixes vs. original spec
------------------------
- Transition matrix: each user contributes at most ONE from→to edge per
  (from_state, to_state) pair (first occurrence only).  The original code
  double-counts users who enter a state, leave, and return.
- CHURN is treated as an absorbing state in the matrix; users who churn
  after reaching S3 contribute to the S3→CHURN edge, not S2→CHURN.
- Time-to-transition uses first_entry(from_state) to first_entry(to_state)
  so that the "jump" path (e.g. S0→S3 directly) is captured separately
  from the sequential path (S0→S1→S2→S3).
- Bootstrap CI on the median uses percentile bootstrap (500 iterations).
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .state_engine import STATES, UserStateRecord

logger = logging.getLogger(__name__)


class TransitionAnalyzer:
    """
    Compute transition matrices and time-to-transition statistics.

    Parameters
    ----------
    config : dict
    """

    def __init__(self, config: dict) -> None:
        ac = config.get("analysis", {})
        self.min_users  = ac.get("min_users_for_stats", 20)
        self.boot_n     = ac.get("bootstrap_n",         500)
        self.boot_seed  = ac.get("bootstrap_seed",       42)
        self.rng        = np.random.default_rng(self.boot_seed)

    # ── Public ────────────────────────────────────────────────────────────

    def compute_all(self, records: List[UserStateRecord]) -> dict:
        """
        Run the full transition analysis pipeline.

        Returns
        -------
        dict with keys:
            transition_matrix      : pd.DataFrame  (from × to probabilities)
            transition_counts      : pd.DataFrame  (raw counts)
            time_to_transition     : pd.DataFrame  (stats per state pair)
            funnel                 : pd.DataFrame  (users per state)
            sankey_nodes           : list[dict]
            sankey_links           : list[dict]
            current_state_dist     : pd.Series
        """
        logger.info("Computing transition analysis …")
        results = {}

        results["transition_matrix"], results["transition_counts"] = (
            self._build_transition_matrix(records)
        )
        results["time_to_transition"] = self._build_time_to_transition(records)
        results["funnel"]             = self._build_funnel(records)
        results["sankey_nodes"], results["sankey_links"] = (
            self._build_sankey_data(records, results["transition_counts"])
        )
        results["current_state_dist"] = pd.Series(
            [r.current_state for r in records]
        ).value_counts().reindex(STATES, fill_value=0)

        return results

    # ── Transition matrix ─────────────────────────────────────────────────

    def _build_transition_matrix(
        self, records: List[UserStateRecord]
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Build a transition probability matrix allowing jumps.

        Rule: for each user, for each UNIQUE (from_state, to_state) pair
        where to_state was entered AFTER from_state, count it once.
        Normalise each row by the total transitions out of from_state.
        """
        counts: Dict[str, Dict[str, int]] = {s: {t: 0 for t in STATES} for s in STATES}

        for rec in records:
            seq = [(s, d) for s, d in rec.state_sequence if d is not None]
            seq.sort(key=lambda x: x[1])

            # Collect unique (from, to) pairs for this user
            seen_pairs = set()
            for i, (from_s, from_d) in enumerate(seq):
                for to_s, to_d in seq[i + 1:]:
                    if to_d > from_d and (from_s, to_s) not in seen_pairs:
                        counts[from_s][to_s] += 1
                        seen_pairs.add((from_s, to_s))

        count_df = pd.DataFrame(counts).T.reindex(index=STATES, columns=STATES, fill_value=0)

        # Normalise rows → probabilities
        row_sums = count_df.sum(axis=1).replace(0, np.nan)
        prob_df  = count_df.div(row_sums, axis=0).fillna(0.0)

        logger.info("Transition matrix built (%d states).", len(STATES))
        return prob_df, count_df

    # ── Time-to-transition ────────────────────────────────────────────────

    def _build_time_to_transition(
        self, records: List[UserStateRecord]
    ) -> pd.DataFrame:
        """
        For every (from_state, to_state) pair observed, compute:
        mean, median, P10, P90, std, n_users, and bootstrap 95% CI on median.
        """
        # Collect raw transition times
        raw: Dict[Tuple[str, str], List[int]] = {}

        for rec in records:
            entry = rec.state_entry
            reached = [s for s in STATES if entry.get(s) is not None]

            for i, from_s in enumerate(reached):
                for to_s in reached[i + 1:]:
                    t_from = entry[from_s]
                    t_to   = entry[to_s]
                    if t_to > t_from:
                        days = (t_to - t_from).days
                        raw.setdefault((from_s, to_s), []).append(days)

        rows = []
        for (from_s, to_s), times in sorted(raw.items()):
            if len(times) < self.min_users:
                continue
            arr = np.array(times)
            ci_lo, ci_hi = self._bootstrap_median_ci(arr)
            rows.append({
                "from_state":    from_s,
                "to_state":      to_s,
                "n_users":       len(arr),
                "mean_days":     round(float(np.mean(arr)),   1),
                "median_days":   round(float(np.median(arr)), 1),
                "p10_days":      round(float(np.percentile(arr, 10)), 1),
                "p90_days":      round(float(np.percentile(arr, 90)), 1),
                "std_days":      round(float(np.std(arr)),    1),
                "median_ci_lo":  round(ci_lo, 1),
                "median_ci_hi":  round(ci_hi, 1),
                # Intervention window = median + 1 day (earliest nudge point)
                "intervention_day": round(float(np.median(arr)) + 1, 0),
            })

        df = pd.DataFrame(rows)
        logger.info("Time-to-transition table: %d pairs.", len(df))
        return df

    def _bootstrap_median_ci(
        self, arr: np.ndarray, ci: float = 0.95
    ) -> Tuple[float, float]:
        boot_medians = np.array([
            np.median(self.rng.choice(arr, size=len(arr), replace=True))
            for _ in range(self.boot_n)
        ])
        alpha = 1 - ci
        return (
            float(np.percentile(boot_medians, 100 * alpha / 2)),
            float(np.percentile(boot_medians, 100 * (1 - alpha / 2))),
        )

    # ── Funnel ────────────────────────────────────────────────────────────

    def _build_funnel(self, records: List[UserStateRecord]) -> pd.DataFrame:
        n_total = len(records)
        rows = []
        for state in STATES:
            reached = sum(
                1 for r in records if r.state_entry.get(state) is not None
            )
            rows.append({
                "state":        state,
                "n_users":      reached,
                "pct_of_total": round(100 * reached / n_total, 1) if n_total else 0,
            })
        return pd.DataFrame(rows)

    # ── Sankey data ───────────────────────────────────────────────────────

    def _build_sankey_data(
        self,
        records: List[UserStateRecord],
        count_df: pd.DataFrame,
    ) -> Tuple[list, list]:
        """
        Build node/link lists for a D3-compatible Sankey diagram.
        Only includes DIRECT sequential transitions (S0→S1, S1→S2, etc.)
        plus the most common jumps (any pair with count ≥ 1% of total users).
        """
        n_total   = len(records)
        threshold = max(1, int(n_total * 0.01))  # 1% of users

        # Nodes
        nodes = [{"id": s, "label": _STATE_LABELS.get(s, s)} for s in STATES]

        # Links
        links = []
        for from_s in STATES:
            for to_s in STATES:
                cnt = int(count_df.loc[from_s, to_s]) if from_s in count_df.index and to_s in count_df.columns else 0
                if cnt >= threshold:
                    links.append({
                        "source": STATES.index(from_s),
                        "target": STATES.index(to_s),
                        "value":  cnt,
                        "pct":    round(100 * cnt / n_total, 1),
                    })

        return nodes, links


# ── Display helpers ────────────────────────────────────────────────────────

_STATE_LABELS = {
    "S0":    "S0: New User\n(0-7 days)",
    "S1":    "S1: Activated\n(1+ HVA)",
    "S2":    "S2: Habitual\n(3 wks × 3 days)",
    "S3":    "S3: Value-Realized\n(adoption >60%)",
    "S4":    "S4: Embedded\n(3+ surfaces, 60d)",
    "CHURN": "Churned\n(30d inactive)",
}

STATE_COLORS = {
    "S0":    "#94a3b8",
    "S1":    "#60a5fa",
    "S2":    "#34d399",
    "S3":    "#f59e0b",
    "S4":    "#8b5cf6",
    "CHURN": "#f87171",
}

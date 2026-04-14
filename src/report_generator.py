"""
report_generator.py
===================
Generates a polished, self-contained HTML report for Skill 1.2A.

All charts are built inline with D3.js (loaded from CDN) so the file
is a single portable HTML — no external assets required beyond internet
access to cdnjs at render time.

Sections
--------
1. KPI cards (current state distribution + funnel headline numbers)
2. User lifecycle funnel (horizontal bar)
3. Transition matrix heatmap (D3 colour-scaled table)
4. Sankey diagram (D3 Sankey)
5. Time-to-transition table (sortable)
6. Intervention windows (highlighted action guide)
7. Methodology notes (transparent about assumptions and limitations)
"""
from __future__ import annotations

import base64
import datetime
import json
import logging
from pathlib import Path
from typing import List

import pandas as pd

from .state_engine import STATES, UserStateRecord
from .transition_analysis import STATE_COLORS, _STATE_LABELS

logger = logging.getLogger(__name__)


class ReportGenerator:
    """
    Render the Skill 1.2A HTML report.

    Parameters
    ----------
    config  : dict
    out_dir : str | Path
    """

    def __init__(self, config: dict, out_dir: str | Path) -> None:
        self.config  = config
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    # ── Public ────────────────────────────────────────────────────────────

    def generate(
        self,
        records:   List[UserStateRecord],
        results:   dict,
        sessions_df: pd.DataFrame,
    ) -> Path:
        logger.info("Rendering HTML report …")

        context = self._build_context(records, results, sessions_df)
        html    = _TEMPLATE.format(**context)

        prefix   = self.config.get("output", {}).get("report_prefix", "state_transition_report")
        date_str = datetime.date.today().strftime("%Y%m%d")
        out_path = self.out_dir / f"{prefix}_{date_str}.html"
        out_path.write_text(html, encoding="utf-8")

        logger.info("Report saved → %s", out_path)
        return out_path

    # ── Context builder ───────────────────────────────────────────────────

    def _build_context(
        self,
        records:     List[UserStateRecord],
        results:     dict,
        sessions_df: pd.DataFrame,
    ) -> dict:

        n_users    = len(records)
        n_sessions = len(sessions_df)
        gen_date   = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

        # ── State distribution for KPI cards ──────────────────────────────
        state_dist  = results["current_state_dist"]
        funnel_df   = results["funnel"]
        t_matrix    = results["transition_matrix"]
        t_counts    = results["transition_counts"]
        ttt_df      = results["time_to_transition"]
        sankey_nodes= results["sankey_nodes"]
        sankey_links= results["sankey_links"]

        # ── KPI card data ──────────────────────────────────────────────────
        kpi_cards_html = self._kpi_cards(state_dist, n_users, records)

        # ── Funnel data for JS ─────────────────────────────────────────────
        funnel_data = funnel_df.to_dict(orient="records")

        # ── Transition matrix JSON for D3 ─────────────────────────────────
        matrix_data = {
            "states": STATES,
            "values": [[round(float(t_matrix.loc[r, c]), 3) for c in STATES] for r in STATES],
            "counts": [[int(t_counts.loc[r, c]) for c in STATES] for r in STATES],
            "colors": STATE_COLORS,
        }

        # ── Time-to-transition table HTML ─────────────────────────────────
        ttt_html = self._ttt_table(ttt_df)

        # ── Intervention guide HTML ────────────────────────────────────────
        intervention_html = self._intervention_guide(ttt_df)

        # ── Sankey JSON ───────────────────────────────────────────────────
        sankey_data = {"nodes": sankey_nodes, "links": sankey_links}

        # ── Methodology notes ─────────────────────────────────────────────
        sc = self.config.get("states", {})
        method_html = self._methodology_notes(sc)

        return dict(
            gen_date         = gen_date,
            n_users          = f"{n_users:,}",
            n_sessions       = f"{n_sessions:,}",
            kpi_cards_html   = kpi_cards_html,
            funnel_data_json = json.dumps(funnel_data),
            matrix_data_json = json.dumps(matrix_data),
            sankey_data_json = json.dumps(sankey_data),
            state_colors_json= json.dumps(STATE_COLORS),
            ttt_html         = ttt_html,
            intervention_html= intervention_html,
            method_html      = method_html,
        )

    # ── HTML fragment builders ────────────────────────────────────────────

    def _kpi_cards(
        self,
        state_dist: pd.Series,
        n_users:    int,
        records:    List[UserStateRecord],
    ) -> str:
        n_churned = sum(1 for r in records if r.churned)
        n_s4      = int(state_dist.get("S4", 0))
        n_s2plus  = sum(int(state_dist.get(s, 0)) for s in ["S2", "S3", "S4"])

        cards = [
            ("Total Users",    f"{n_users:,}",                       "#60a5fa", "analysed cohort"),
            ("Reached S2+",    f"{n_s2plus:,}",                      "#34d399", f"{100*n_s2plus/max(n_users,1):.1f}% habitual or beyond"),
            ("Power Users S4", f"{n_s4:,}",                          "#8b5cf6", f"{100*n_s4/max(n_users,1):.1f}% fully embedded"),
            ("Churned",        f"{n_churned:,}",                     "#f87171", f"{100*n_churned/max(n_users,1):.1f}% (30-day gap)"),
        ]
        html = ""
        for label, val, color, sub in cards:
            html += f"""
            <div class="kpi-card">
              <div class="kpi-label">{label}</div>
              <div class="kpi-value" style="color:{color}">{val}</div>
              <div class="kpi-sub">{sub}</div>
            </div>"""
        return html

    def _ttt_table(self, df: pd.DataFrame) -> str:
        if df.empty:
            return "<p class='muted'>No transition pairs with sufficient data.</p>"

        rows = ""
        for _, r in df.iterrows():
            from_color = STATE_COLORS.get(r["from_state"], "#888")
            to_color   = STATE_COLORS.get(r["to_state"],   "#888")
            is_direct  = _is_sequential(r["from_state"], r["to_state"])
            jump_badge = "" if is_direct else '<span class="badge-jump">jump</span>'
            rows += f"""
            <tr>
              <td><span class="state-pill" style="background:{from_color}22;color:{from_color};border-color:{from_color}44">{r['from_state']}</span></td>
              <td><span class="state-pill" style="background:{to_color}22;color:{to_color};border-color:{to_color}44">{r['to_state']}</span> {jump_badge}</td>
              <td class="num">{r['n_users']:,}</td>
              <td class="num">{r['mean_days']}</td>
              <td class="num bold">{r['median_days']} <small class="muted">[{r['median_ci_lo']}–{r['median_ci_hi']}]</small></td>
              <td class="num">{r['p10_days']}</td>
              <td class="num">{r['p90_days']}</td>
              <td class="num">{r['std_days']}</td>
              <td class="num intervention">{int(r['intervention_day'])}</td>
            </tr>"""

        return f"""
        <table id="ttt-table" class="data-table">
          <thead>
            <tr>
              <th>From</th><th>To</th><th>N Users</th>
              <th>Mean (d)</th><th>Median [95% CI]</th>
              <th>P10 (d)</th><th>P90 (d)</th><th>Std</th>
              <th title="Suggested day for product intervention">Intervention Day</th>
            </tr>
          </thead>
          <tbody>{rows}</tbody>
        </table>"""

    def _intervention_guide(self, df: pd.DataFrame) -> str:
        if df.empty:
            return ""

        # Only sequential transitions for the guide
        seq_df = df[df.apply(lambda r: _is_sequential(r["from_state"], r["to_state"]), axis=1)]

        items = ""
        nudge_text = {
            ("S0", "S1"): "Send activation guide + first HVA prompt on day {d}",
            ("S1", "S2"): "Trigger habit-formation email sequence on day {d}",
            ("S2", "S3"): "Highlight advanced features that reduce editing on day {d}",
            ("S3", "S4"): "Showcase integrations and multi-surface workflows on day {d}",
        }

        for _, r in seq_df.iterrows():
            key  = (r["from_state"], r["to_state"])
            day  = int(r["intervention_day"])
            text = nudge_text.get(key, "Follow up with users on day {d}").format(d=day)
            fc   = STATE_COLORS.get(r["from_state"], "#888")
            tc   = STATE_COLORS.get(r["to_state"],   "#888")
            p90  = r["p90_days"]
            items += f"""
            <div class="intervention-item">
              <div class="intervention-arrow">
                <span class="state-pill" style="background:{fc}22;color:{fc};border-color:{fc}44">{r['from_state']}</span>
                <span class="arrow">→</span>
                <span class="state-pill" style="background:{tc}22;color:{tc};border-color:{tc}44">{r['to_state']}</span>
              </div>
              <div class="intervention-body">
                <div class="intervention-action">{text}</div>
                <div class="intervention-meta">
                  Median: <b>{r['median_days']}d</b> &nbsp;|&nbsp;
                  P90: <b>{p90}d</b> &nbsp;|&nbsp;
                  <span class="warn">Act before day {int(p90)} or user likely churns</span>
                </div>
              </div>
            </div>"""
        return items

    def _methodology_notes(self, sc: dict) -> str:
        churn_gap  = sc.get("churn_gap_days",              30)
        s2_wks     = sc.get("s2_consecutive_weeks",         3)
        s2_days    = sc.get("s2_active_days_per_week",      3)
        s3_thresh  = sc.get("s3_adoption_rate_threshold",   0.60)
        s3_proxy   = sc.get("s3_edit_proxy_min_turns",      5)
        s4_surf    = sc.get("s4_min_surfaces",              3)
        s4_days    = sc.get("s4_sustained_days",            60)

        return f"""
        <ul class="method-list">
          <li><b>S0</b>: All users begin here at registration date.</li>
          <li><b>S1 (Activated)</b>: First session with a High-Value Action (HVA).
            HVAs are detected by: session ≥ 20 min, message_count ≥ 5, or a
            code/data tool used.</li>
          <li><b>S2 (Habitual)</b>: {s2_wks} <em>consecutive</em> ISO calendar weeks
            (Mon–Sun) each with ≥ {s2_days} distinct active days. If any qualifying
            week is broken, the streak resets.</li>
          <li><b>S3 (Value-Realized)</b>: Requires S2 <em>plus</em> an adoption-rate proxy
            &gt; {int(s3_thresh*100)}%. Proxy = fraction of sessions with
            message_count ≥ {s3_proxy} turns (short sessions imply the user accepted
            AI output rather than iteratively editing).</li>
          <li><b>S4 (Embedded)</b>: Requires S3 <em>plus</em> ≥ {s4_surf} distinct
            tools used across all sessions <em>plus</em> the user's session history
            spans ≥ {s4_days} days.</li>
          <li><b>CHURN</b>: No session for ≥ {churn_gap} days before the observation
            end date. This is a flag, not an absorbing state — re-engagement is possible.</li>
          <li><b>Transition matrix</b>: Each user contributes at most one edge per
            (from, to) state pair. CHURN is not a "from" state (no transitions out
            of churn are modelled here).</li>
          <li><b>Adoption-rate limitation</b>: The message_count proxy for S3 is
            imperfect. Short conversations could mean quick rejection rather than
            acceptance. Validate with A/B test or edit-distance data if available.</li>
          <li><b>Bootstrap CI</b>: 95% percentile bootstrap on the median
            (500 iterations).</li>
        </ul>"""


def _is_sequential(from_s: str, to_s: str) -> bool:
    """Return True if this is a direct sequential transition (no skip)."""
    seq = ["S0", "S1", "S2", "S3", "S4", "CHURN"]
    try:
        return seq.index(to_s) == seq.index(from_s) + 1
    except ValueError:
        return False


# ═══════════════════════════════════════════════════════════════════════════
# HTML TEMPLATE
# ═══════════════════════════════════════════════════════════════════════════

_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Skill 1.2A — State Transition Analysis</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/d3/7.9.0/d3.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/d3-sankey/0.12.3/d3-sankey.min.js"></script>
<link href="https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500;600&display=swap" rel="stylesheet"/>
<style>
/* ── Reset & tokens ───────────────────────────────────────────────────── */
*, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
:root {{
  --bg:       #0f1117;
  --surface:  #1a1d27;
  --surface2: #22263a;
  --border:   #2e3348;
  --text:     #e2e8f0;
  --muted:    #64748b;
  --accent:   #6366f1;
  --accent2:  #a78bfa;
  --s0: #94a3b8; --s1: #60a5fa; --s2: #34d399;
  --s3: #f59e0b; --s4: #8b5cf6; --churn: #f87171;
  --font-display: 'DM Serif Display', serif;
  --font-body:    'DM Sans', sans-serif;
  --font-mono:    'DM Mono', monospace;
  --radius: 12px;
}}
body {{ font-family: var(--font-body); background: var(--bg); color: var(--text);
       font-size: 15px; line-height: 1.6; min-height: 100vh; }}

/* ── Header ───────────────────────────────────────────────────────────── */
header {{
  background: linear-gradient(135deg, #1a1d27 0%, #12151f 100%);
  border-bottom: 1px solid var(--border);
  padding: 2.5rem 3rem 2rem;
  position: relative; overflow: hidden;
}}
header::before {{
  content: ''; position: absolute; top: -60px; right: -60px;
  width: 300px; height: 300px; border-radius: 50%;
  background: radial-gradient(circle, #6366f130 0%, transparent 70%);
  pointer-events: none;
}}
header h1 {{
  font-family: var(--font-display); font-size: 2rem; font-weight: 400;
  letter-spacing: -0.02em; color: var(--text);
  background: linear-gradient(135deg, #e2e8f0, var(--accent2));
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}}
header p {{ color: var(--muted); font-size: 0.9rem; margin-top: 0.4rem; }}
.meta-row {{ display: flex; gap: 1.2rem; margin-top: 1rem; flex-wrap: wrap; }}
.meta-pill {{
  background: var(--surface2); border: 1px solid var(--border);
  border-radius: 99px; padding: 0.25rem 0.9rem;
  font-size: 0.78rem; color: var(--muted); font-family: var(--font-mono);
}}

/* ── Layout ───────────────────────────────────────────────────────────── */
main {{ max-width: 1280px; margin: 0 auto; padding: 2.5rem 2rem; }}
.section {{ margin-bottom: 3.5rem; }}
.section-title {{
  font-family: var(--font-display); font-size: 1.25rem; font-weight: 400;
  color: var(--text); margin-bottom: 1.2rem;
  display: flex; align-items: center; gap: 0.7rem;
}}
.section-title::before {{
  content: ''; display: inline-block; width: 4px; height: 1.2em;
  background: linear-gradient(180deg, var(--accent), var(--accent2));
  border-radius: 2px;
}}
.card {{
  background: var(--surface); border: 1px solid var(--border);
  border-radius: var(--radius); overflow: hidden;
}}
.card-body {{ padding: 1.5rem; }}
.card-title {{
  font-size: 0.78rem; font-weight: 600; text-transform: uppercase;
  letter-spacing: .08em; color: var(--muted);
  padding: 0.8rem 1.5rem; border-bottom: 1px solid var(--border);
}}

/* ── KPI Grid ─────────────────────────────────────────────────────────── */
.kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px,1fr)); gap: 1rem; }}
.kpi-card {{
  background: var(--surface); border: 1px solid var(--border);
  border-radius: var(--radius); padding: 1.4rem 1.2rem;
  transition: border-color 0.2s;
}}
.kpi-card:hover {{ border-color: var(--accent); }}
.kpi-label {{ font-size: 0.75rem; text-transform: uppercase; letter-spacing: .07em; color: var(--muted); }}
.kpi-value {{ font-family: var(--font-display); font-size: 2.2rem; margin: 0.3rem 0 0.1rem; }}
.kpi-sub   {{ font-size: 0.78rem; color: var(--muted); }}

/* ── State pill / badge ───────────────────────────────────────────────── */
.state-pill {{
  display: inline-block; padding: 0.15rem 0.55rem; border-radius: 99px;
  font-size: 0.78rem; font-weight: 600; border: 1px solid;
  font-family: var(--font-mono);
}}
.badge-jump {{
  display: inline-block; background: #f59e0b22; color: #f59e0b;
  border: 1px solid #f59e0b44; border-radius: 99px;
  font-size: 0.7rem; padding: 0.1rem 0.4rem; margin-left: 0.3rem;
  font-family: var(--font-mono);
}}

/* ── Data table ───────────────────────────────────────────────────────── */
.data-table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; }}
.data-table th {{
  background: var(--surface2); color: var(--muted);
  text-transform: uppercase; letter-spacing: .06em; font-size: 0.73rem;
  padding: 0.65rem 0.9rem; text-align: left; border-bottom: 1px solid var(--border);
  white-space: nowrap; cursor: pointer; user-select: none;
}}
.data-table th:hover {{ color: var(--text); }}
.data-table td {{ padding: 0.6rem 0.9rem; border-bottom: 1px solid var(--border); }}
.data-table tr:last-child td {{ border-bottom: none; }}
.data-table tr:hover td {{ background: var(--surface2); }}
.num {{ text-align: right; font-family: var(--font-mono); }}
.bold {{ font-weight: 600; }}
.muted {{ color: var(--muted); font-size: 0.8rem; }}
.intervention {{ color: var(--accent2); font-weight: 600; font-family: var(--font-mono); }}

/* ── Intervention guide ───────────────────────────────────────────────── */
.intervention-grid {{ display: grid; gap: 1rem; }}
.intervention-item {{
  background: var(--surface); border: 1px solid var(--border);
  border-radius: var(--radius); padding: 1.2rem 1.4rem;
  display: flex; align-items: flex-start; gap: 1.2rem;
  transition: border-color 0.2s;
}}
.intervention-item:hover {{ border-color: var(--accent); }}
.intervention-arrow {{ display: flex; align-items: center; gap: 0.4rem; flex-shrink: 0; }}
.arrow {{ color: var(--muted); font-size: 1.1rem; }}
.intervention-action {{ font-weight: 500; margin-bottom: 0.3rem; }}
.intervention-meta {{ font-size: 0.82rem; color: var(--muted); }}
.warn {{ color: #fbbf24; }}

/* ── Method list ──────────────────────────────────────────────────────── */
.method-list {{ padding-left: 1.4rem; }}
.method-list li {{ margin-bottom: 0.6rem; color: var(--muted); font-size: 0.88rem; }}
.method-list li b {{ color: var(--text); }}

/* ── Warning banner ───────────────────────────────────────────────────── */
.warn-banner {{
  background: #f59e0b11; border: 1px solid #f59e0b33;
  border-radius: 8px; padding: 0.8rem 1.2rem;
  font-size: 0.85rem; color: #fbbf24; margin-bottom: 1.2rem;
}}

/* ── SVG charts ───────────────────────────────────────────────────────── */
.chart-wrap {{
  background: var(--surface); border: 1px solid var(--border);
  border-radius: var(--radius); overflow: hidden;
}}
.chart-title {{
  font-size: 0.78rem; font-weight: 600; text-transform: uppercase;
  letter-spacing: .07em; color: var(--muted);
  padding: 0.85rem 1.4rem; border-bottom: 1px solid var(--border);
}}
svg text {{ font-family: var(--font-body); }}

/* ── Two-col grid ─────────────────────────────────────────────────────── */
.two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; }}
@media(max-width: 900px) {{ .two-col {{ grid-template-columns: 1fr; }} }}

/* ── Footer ───────────────────────────────────────────────────────────── */
footer {{
  text-align: center; padding: 2rem; color: var(--muted); font-size: 0.8rem;
  border-top: 1px solid var(--border);
}}
</style>
</head>
<body>

<!-- ═══ HEADER ══════════════════════════════════════════════════════════ -->
<header>
  <h1>Skill 1.2A — State Transition &amp; Time-to-Transition Analysis</h1>
  <p>ChatGPT for Work · User Lifecycle Progression</p>
  <div class="meta-row">
    <span class="meta-pill">📅 {gen_date}</span>
    <span class="meta-pill">👥 {n_users} users</span>
    <span class="meta-pill">📋 {n_sessions} sessions</span>
  </div>
</header>

<main>

<!-- ═══ 1. KPI CARDS ════════════════════════════════════════════════════ -->
<div class="section">
  <div class="section-title">Overview</div>
  <div class="kpi-grid">{kpi_cards_html}</div>
</div>

<!-- ═══ 2. FUNNEL ═══════════════════════════════════════════════════════ -->
<div class="section">
  <div class="section-title">User Lifecycle Funnel</div>
  <div class="chart-wrap">
    <div class="chart-title">Cumulative users reaching each state (ever)</div>
    <div id="funnel-chart" style="padding:1.5rem 1.5rem 1rem;"></div>
  </div>
</div>

<!-- ═══ 3. TRANSITION MATRIX + SANKEY ═══════════════════════════════════ -->
<div class="section">
  <div class="section-title">Transition Probabilities</div>
  <div class="warn-banner">
    ⚑ The matrix shows probabilities of observed transitions allowing jumps.
    Each user contributes at most one edge per (from, to) pair to avoid double-counting.
    CHURN is included as a destination only.
  </div>
  <div class="two-col">
    <div class="chart-wrap">
      <div class="chart-title">Transition Matrix Heatmap (row = from, col = to)</div>
      <div id="matrix-chart"></div>
    </div>
    <div class="chart-wrap">
      <div class="chart-title">Sankey Flow Diagram</div>
      <div id="sankey-chart"></div>
    </div>
  </div>
</div>

<!-- ═══ 4. TIME-TO-TRANSITION ═══════════════════════════════════════════ -->
<div class="section">
  <div class="section-title">Time-to-Transition Statistics</div>
  <div class="warn-banner">
    ⚑ "Jump" transitions (e.g. S0→S3) reflect users who skipped intermediate states.
    Median CI uses 95% percentile bootstrap (500 iterations).
    Intervention Day = median + 1 (earliest suggested nudge point).
  </div>
  <div class="card">
    <div class="card-title">All observed state pairs · click column headers to sort</div>
    <div style="overflow-x:auto; padding: 0.5rem 0;">
      {ttt_html}
    </div>
  </div>
</div>

<!-- ═══ 5. INTERVENTION GUIDE ════════════════════════════════════════════ -->
<div class="section">
  <div class="section-title">Intervention Windows (Sequential Transitions)</div>
  <div class="intervention-grid">
    {intervention_html}
  </div>
</div>

<!-- ═══ 6. METHODOLOGY ═══════════════════════════════════════════════════ -->
<div class="section">
  <div class="section-title">Methodology &amp; Limitations</div>
  <div class="card">
    <div class="card-body">{method_html}</div>
  </div>
</div>

</main>
<footer>Skill 1.2A — State Transition Analysis &nbsp;|&nbsp; {gen_date}</footer>

<!-- ═══ D3 CHARTS ════════════════════════════════════════════════════════ -->
<script>
const FUNNEL_DATA   = {funnel_data_json};
const MATRIX_DATA   = {matrix_data_json};
const SANKEY_DATA   = {sankey_data_json};
const STATE_COLORS  = {state_colors_json};
const STATES        = ["S0","S1","S2","S3","S4","CHURN"];

// ── Colour helpers ──────────────────────────────────────────────────────
function stateColor(s) {{ return STATE_COLORS[s] || "#888"; }}

// ══════════════════════════════════════════════════════════════════════════
// FUNNEL CHART — horizontal bar
// ══════════════════════════════════════════════════════════════════════════
(function() {{
  const el   = document.getElementById("funnel-chart");
  const W    = el.offsetWidth || 700;
  const H    = FUNNEL_DATA.length * 52 + 40;
  const ML   = 120, MR = 60, MT = 10, MB = 30;
  const iW   = W - ML - MR;
  const iH   = H - MT - MB;

  const maxN = d3.max(FUNNEL_DATA, d => d.n_users);

  const x = d3.scaleLinear().domain([0, maxN]).range([0, iW]);
  const y = d3.scaleBand()
    .domain(FUNNEL_DATA.map(d => d.state))
    .range([0, iH]).padding(0.35);

  const svg = d3.select(el).append("svg")
    .attr("width", W).attr("height", H);
  const g = svg.append("g").attr("transform", `translate(${{ML}},${{MT}})`);

  // Gridlines
  g.append("g").attr("class","grid")
    .selectAll("line")
    .data(x.ticks(5))
    .join("line")
      .attr("x1", d => x(d)).attr("x2", d => x(d))
      .attr("y1", 0).attr("y2", iH)
      .attr("stroke","#2e3348").attr("stroke-width",1);

  // Bars
  g.selectAll(".bar")
    .data(FUNNEL_DATA)
    .join("rect")
      .attr("class","bar")
      .attr("x", 0)
      .attr("y", d => y(d.state))
      .attr("width", 0)
      .attr("height", y.bandwidth())
      .attr("rx", 4)
      .attr("fill", d => stateColor(d.state))
      .attr("opacity", 0.85)
    .transition().duration(800).delay((d,i) => i*80)
      .attr("width", d => x(d.n_users));

  // Labels: count + %
  g.selectAll(".bar-label")
    .data(FUNNEL_DATA)
    .join("text")
      .attr("x", d => x(d.n_users) + 8)
      .attr("y", d => y(d.state) + y.bandwidth()/2)
      .attr("dy", "0.35em")
      .attr("fill", "#94a3b8")
      .attr("font-size", "12px")
      .attr("font-family", "'DM Mono', monospace")
      .text(d => `${{d.n_users.toLocaleString()}}  (${{d.pct_of_total}}%)`);

  // Y axis
  g.append("g")
    .call(d3.axisLeft(y).tickSize(0))
    .call(gx => gx.select(".domain").remove())
    .selectAll("text")
      .attr("fill", d => stateColor(d))
      .attr("font-size","13px")
      .attr("font-family","'DM Mono',monospace")
      .attr("font-weight","600");
}})();

// ══════════════════════════════════════════════════════════════════════════
// TRANSITION MATRIX HEATMAP
// ══════════════════════════════════════════════════════════════════════════
(function() {{
  const el    = document.getElementById("matrix-chart");
  const states= MATRIX_DATA.states;
  const vals  = MATRIX_DATA.values;
  const cnts  = MATRIX_DATA.counts;
  const n     = states.length;
  const cellW = 68, cellH = 48, labelW = 72, labelH = 36;
  const W     = labelW + n * cellW + 20;
  const H     = labelH + n * cellH + 20;

  const colorScale = d3.scaleSequential()
    .domain([0, 1])
    .interpolator(d3.interpolateBlues);

  const svg = d3.select(el).append("svg")
    .attr("width", W).attr("height", H);

  // Column headers
  svg.selectAll(".col-label")
    .data(states)
    .join("text")
      .attr("x", (d,i) => labelW + i*cellW + cellW/2)
      .attr("y", labelH - 6)
      .attr("text-anchor","middle")
      .attr("fill", d => stateColor(d))
      .attr("font-size","11px")
      .attr("font-family","'DM Mono',monospace")
      .attr("font-weight","600")
      .text(d => d);

  // Row headers
  svg.selectAll(".row-label")
    .data(states)
    .join("text")
      .attr("x", labelW - 8)
      .attr("y", (d,i) => labelH + i*cellH + cellH/2)
      .attr("text-anchor","end")
      .attr("dominant-baseline","middle")
      .attr("fill", d => stateColor(d))
      .attr("font-size","11px")
      .attr("font-family","'DM Mono',monospace")
      .attr("font-weight","600")
      .text(d => d);

  // Cells
  const flat = [];
  states.forEach((from,r) => states.forEach((to,c) => {{
    flat.push({{ from, to, r, c, val: vals[r][c], cnt: cnts[r][c] }});
  }}));

  const cellG = svg.selectAll(".cell")
    .data(flat)
    .join("g")
      .attr("class","cell")
      .attr("transform", d => `translate(${{labelW + d.c*cellW}},${{labelH + d.r*cellH}})`);

  cellG.append("rect")
    .attr("width", cellW-2).attr("height", cellH-2)
    .attr("rx", 4)
    .attr("fill", d => d.val > 0 ? colorScale(d.val) : "#1a1d27")
    .attr("stroke","#2e3348").attr("stroke-width","1");

  cellG.append("text")
    .attr("x", cellW/2).attr("y", cellH/2 - 5)
    .attr("text-anchor","middle").attr("dominant-baseline","middle")
    .attr("fill", d => d.val > 0.3 ? "#0f172a" : "#e2e8f0")
    .attr("font-size","11px").attr("font-weight","600")
    .attr("font-family","'DM Mono',monospace")
    .text(d => d.val > 0 ? `${{(d.val*100).toFixed(0)}}%` : "");

  cellG.append("text")
    .attr("x", cellW/2).attr("y", cellH/2 + 9)
    .attr("text-anchor","middle").attr("dominant-baseline","middle")
    .attr("fill", d => d.val > 0.3 ? "#0f172a88" : "#64748b")
    .attr("font-size","9px")
    .attr("font-family","'DM Mono',monospace")
    .text(d => d.cnt > 0 ? `n=${{d.cnt}}` : "");
}})();

// ══════════════════════════════════════════════════════════════════════════
// SANKEY DIAGRAM
// ══════════════════════════════════════════════════════════════════════════
(function() {{
  if (!SANKEY_DATA.links.length) return;
  const el  = document.getElementById("sankey-chart");
  const W   = el.offsetWidth || 420;
  const H   = 360;
  const PAD = {{ top:20, right:20, bottom:20, left:20 }};

  const sankey = d3.sankey()
    .nodeId(d => d.index)
    .nodeWidth(14)
    .nodePadding(18)
    .extent([[PAD.left, PAD.top], [W - PAD.right, H - PAD.bottom]]);

  // Clone data (d3-sankey mutates)
  const graph = sankey({{
    nodes: SANKEY_DATA.nodes.map((d,i) => Object.assign({{}}, d, {{index:i}})),
    links: SANKEY_DATA.links.map(d => Object.assign({{}}, d)),
  }});

  const svg = d3.select(el).append("svg").attr("width",W).attr("height",H);

  // Links
  svg.append("g").selectAll("path")
    .data(graph.links)
    .join("path")
      .attr("d", d3.sankeyLinkHorizontal())
      .attr("fill","none")
      .attr("stroke", d => stateColor(STATES[d.source.index]))
      .attr("stroke-width", d => Math.max(1, d.width))
      .attr("stroke-opacity", 0.35)
    .append("title")
      .text(d => `${{STATES[d.source.index]}} → ${{STATES[d.target.index]}}: ${{d.value}} users (${{d.pct}}%)`);

  // Nodes
  svg.append("g").selectAll("rect")
    .data(graph.nodes)
    .join("rect")
      .attr("x", d => d.x0).attr("y", d => d.y0)
      .attr("height", d => d.y1 - d.y0)
      .attr("width", d => d.x1 - d.x0)
      .attr("rx", 3)
      .attr("fill", d => stateColor(STATES[d.index]))
      .attr("opacity", 0.9);

  // Labels
  svg.append("g").selectAll("text")
    .data(graph.nodes)
    .join("text")
      .attr("x", d => d.x0 < W/2 ? d.x1 + 6 : d.x0 - 6)
      .attr("y", d => (d.y0 + d.y1) / 2)
      .attr("dy","0.35em")
      .attr("text-anchor", d => d.x0 < W/2 ? "start" : "end")
      .attr("fill","#e2e8f0")
      .attr("font-size","11px")
      .attr("font-family","'DM Mono',monospace")
      .text(d => STATES[d.index]);
}})();

// ══════════════════════════════════════════════════════════════════════════
// SORTABLE TABLE
// ══════════════════════════════════════════════════════════════════════════
(function() {{
  const table = document.getElementById("ttt-table");
  if (!table) return;
  const headers = table.querySelectorAll("th");
  let sortCol = -1, asc = true;

  headers.forEach((th, i) => {{
    th.addEventListener("click", () => {{
      asc = (sortCol === i) ? !asc : true;
      sortCol = i;
      const tbody = table.querySelector("tbody");
      const rows  = Array.from(tbody.querySelectorAll("tr"));
      rows.sort((a, b) => {{
        const ta = a.cells[i].innerText.replace(/[^0-9.-]/g,"");
        const tb = b.cells[i].innerText.replace(/[^0-9.-]/g,"");
        const na = parseFloat(ta), nb = parseFloat(tb);
        const va = isNaN(na) ? ta : na;
        const vb = isNaN(nb) ? tb : nb;
        return asc ? (va > vb ? 1 : -1) : (va < vb ? 1 : -1);
      }});
      rows.forEach(r => tbody.appendChild(r));
      headers.forEach(h => h.textContent = h.textContent.replace(/ [▲▼]/,""));
      th.textContent += asc ? " ▲" : " ▼";
    }});
  }});
}})();
</script>
</body>
</html>"""

# Skill 1.2A — State Transition & Time-to-Transition Analysis

## Quick Start
```bash
pip install pandas numpy scipy pyyaml
python run_analysis.py                         # uses existing sample data
python run_analysis.py --generate-sample       # regenerate 5,000 user dataset
python run_analysis.py --data your_data.csv    # use real data
```

## Output
- `output/reports/state_transition_report_YYYYMMDD.html` — self-contained HTML report
- `output/user_states.csv` — per-user state assignments

## States
| State | Definition |
|---|---|
| S0 | New user (0–7 days since registration) |
| S1 | Activated (≥1 High-Value Action) |
| S2 | Habitual (3 consecutive calendar weeks × ≥3 active days/week) |
| S3 | Value-Realized (S2 + adoption rate proxy >60%) |
| S4 | Embedded (S3 + ≥3 tool surfaces + 60-day span) |
| CHURN | No session for ≥30 days before observation end |

## Input Data Format
| Column | Type | Description |
|---|---|---|
| user_id | str | Unique user identifier |
| session_id | str | Unique session identifier |
| session_date | date | YYYY-MM-DD |
| registration_date | date | YYYY-MM-DD |
| message_count | int | Messages in session |
| session_duration_min | float | Duration in minutes |
| tools_used | str | Tool name (single value) |
| plan_type | str | free / pro / enterprise |

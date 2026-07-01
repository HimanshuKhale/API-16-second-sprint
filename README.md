# Khel AI Sprint 2 - Pressure Stability Index API

This FastAPI project implements **Example API 16 — Pressure Stability Index**.

It does not calculate one ready-made cricket formula. It converts a qualitative question into a quantitative pipeline:

> When the match becomes difficult, how reliably does this batter perform?

## What the API measures

### 1. Team pressure
The batting team is under pressure when:

- required run rate is higher than current run rate or par run rate,
- wickets have fallen,
- death overs increase target pressure,
- recent dot balls build pressure,
- semantic shot-risk events increase pressure, such as catch probability, low control, or risky/mishit shots.

### 2. Batter pressure handling
The batter is measured only on pressure balls. The API then calculates:

- p = mean runs under pressure
- q = strike rate under pressure
- r = dismissal probability under pressure
- s = standard deviation of pressure runs
- t = pressure participation rate

### 3. Final index

```text
Pressure Stability Index = 100 * (0.40*stability + 0.45*effectiveness + 0.15*pressure_relief)
```

Labels:

- 85+ = elite under pressure
- 70–84 = reliable under pressure
- 55–69 = steady but limited
- 40–54 = volatile under pressure
- below 40 = struggles under pressure

## Project structure

```text
khel_pressure_stability_api/
  app/
    __init__.py
    config.py
    main.py
    schemas.py
    services.py
  requirements.txt
  README.md
```

## Install and run

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

## Main endpoint

```http
POST /api/v1/pressure-stability/batter
```

Example body:

```json
{
  "batter": "Player Name",
  "data_url": "https://raw.githubusercontent.com/HimanshuKhale/datasets_cricket/refs/heads/main/ball_training_features.csv",
  "include_ball_trace": true,
  "max_trace_rows": 20,
  "params": {
    "conventional_run_rate": 7.5,
    "high_required_run_rate": 9.0,
    "high_wicket_count": 4,
    "pressure_cutoff": 0.6,
    "recent_window_balls": 6,
    "min_pressure_balls": 6
  }
}
```

## Upload endpoint

```http
POST /api/v1/pressure-stability/upload
```

Use this when the CSV is local. Upload a CSV and pass `batter` or `batter_id` as form fields.

## Live pressure endpoint

```http
POST /api/v1/pressure/live-ball
```

Example body:

```json
{
  "current_score": 86,
  "wickets_fallen": 5,
  "legal_balls_bowled": 78,
  "target": 168,
  "recent_dot_balls": 4,
  "recent_window_balls": 6,
  "catch_probability": 0.25,
  "shot_risk_score": 0.5,
  "batter_control_score": 0.4
}
```

## CSV column compatibility

The service tries to auto-detect common column names:

- batter, striker, batsman, player_name
- batter_id, striker_id, player_id
- runs_batter, batter_runs, batsman_runs, runs
- total_runs, delivery_total, runs_this_ball, target_total_runs
- current_score, team_score, cumulative_score
- wickets_fallen, cumulative_wickets
- legal_balls_bowled, ball_number_in_innings
- required_run_rate, rrr
- current_run_rate, crr
- is_wicket, dismissal_flag, target_is_wicket
- is_boundary, boundary_flag
- is_dot_ball, dot_ball
- match_phase, phase
- catch_probability, shot_risk_score, batter_control_score

If state columns are missing, it derives cumulative score, wickets, balls, current run rate, and phase from row order.

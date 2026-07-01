from __future__ import annotations

import io

import pandas as pd
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .config import APP_TITLE, APP_VERSION, DEFAULT_DATASET_URL
from .schemas import BatterPressureRequest, LiveBallPressureRequest, PressureParams
from .services import PressureStabilityService

app = FastAPI(title=APP_TITLE, version=APP_VERSION)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "name": APP_TITLE,
        "version": APP_VERSION,
        "purpose": "Convert qualitative cricket pressure into normalized quantitative pressure handling metrics for a batter.",
        "default_dataset": DEFAULT_DATASET_URL,
        "docs": "/docs",
    }


@app.get("/api/v1/explain")
def explain():
    return {
        "analytical_question": "When the match becomes difficult, how reliably does this batter perform?",
        "team_pressure": "The batting side is under pressure when required rate rises above current/par rate, wickets fall, recent dots build up, death overs arrive, or semantic risk events occur.",
        "batter_pressure_handling": "The batter is evaluated only inside pressure balls: runs, strike rate, dismissal risk, volatility, pressure relief, control, and boundaries.",
        "raw_variables_a_to_h": {
            "a": "runs",
            "b": "balls",
            "c": "required_run_rate/current_run_rate gap",
            "d": "wickets_fallen",
            "e": "dismissal_flag",
            "f": "boundary_count",
            "g": "match_phase",
            "h": "match_result, optional join from match_results.csv",
        },
        "derived_variables_p_to_t": {
            "p": "mean runs under pressure",
            "q": "strike rate under pressure",
            "r": "dismissal probability under pressure",
            "s": "standard deviation of pressure runs",
            "t": "pressure participation rate",
        },
        "final_components": {
            "x": "stability component: inverse coefficient of variation plus pressure-delta consistency",
            "y": "effectiveness component: strike-rate, runs, survival, boundary rate, and control",
            "z": "Pressure Stability Index: 100 * (0.40*x + 0.45*y + 0.15*pressure_relief)",
        },
    }


@app.post("/api/v1/pressure-stability/batter")
def pressure_stability_for_batter(req: BatterPressureRequest):
    try:
        service = PressureStabilityService(req.params)
        df = service.read_dataset(req.data_url)
        return service.batter_pressure_stability(
            df,
            batter=req.batter,
            batter_id=req.batter_id,
            include_ball_trace=req.include_ball_trace,
            max_trace_rows=req.max_trace_rows,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/pressure-stability/upload")
async def pressure_stability_from_upload(
    file: UploadFile = File(...),
    batter: str | None = Form(None),
    batter_id: str | None = Form(None),
    include_ball_trace: bool = Form(False),
    max_trace_rows: int = Form(20),
):
    if not batter and not batter_id:
        raise HTTPException(status_code=400, detail="Provide batter or batter_id")
    try:
        content = await file.read()
        df = pd.read_csv(io.BytesIO(content))
        service = PressureStabilityService(PressureParams())
        return service.batter_pressure_stability(
            df,
            batter=batter,
            batter_id=batter_id,
            include_ball_trace=include_ball_trace,
            max_trace_rows=max_trace_rows,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/pressure/live-ball")
def live_ball_pressure(req: LiveBallPressureRequest):
    try:
        service = PressureStabilityService(PressureParams(conventional_run_rate=req.conventional_run_rate))
        return service.live_ball_pressure(req)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

from typing import Any, Optional
from pydantic import BaseModel, Field, HttpUrl, model_validator
from .config import DEFAULT_DATASET_URL


class PressureParams(BaseModel):
    """Tunable cricket assumptions for converting qualitative pressure into numbers."""

    conventional_run_rate: float = Field(7.5, ge=0, description="Fallback par run rate when target/RRR is not available")
    high_required_run_rate: float = Field(9.0, ge=0, description="RRR threshold that clearly indicates chase pressure")
    high_wicket_count: int = Field(4, ge=0, le=10, description="Wickets threshold that indicates batting-side pressure")
    pressure_cutoff: float = Field(0.60, ge=0, le=1, description="Ball is treated as high-pressure above this pressure index")
    recent_window_balls: int = Field(6, ge=1, le=24, description="Window for recent dot-ball pressure")
    min_pressure_balls: int = Field(6, ge=1, description="Minimum sample size for confident batter-level interpretation")


class BatterPressureRequest(BaseModel):
    batter: Optional[str] = Field(None, description="Batter name; partial case-insensitive match is allowed")
    batter_id: Optional[str] = Field(None, description="Batter/player id if available in the dataset")
    data_url: str = Field(DEFAULT_DATASET_URL, description="CSV URL or local path readable by pandas")
    params: PressureParams = Field(default_factory=PressureParams)
    include_ball_trace: bool = Field(False, description="Return pressure balls used in the calculation")
    max_trace_rows: int = Field(20, ge=1, le=200)

    @model_validator(mode="after")
    def require_batter_or_id(self):
        if not self.batter and not self.batter_id:
            raise ValueError("Provide either batter or batter_id")
        return self


class UploadBatterPressureRequest(BaseModel):
    batter: Optional[str] = None
    batter_id: Optional[str] = None
    params: PressureParams = Field(default_factory=PressureParams)
    include_ball_trace: bool = False
    max_trace_rows: int = Field(20, ge=1, le=200)


class LiveBallPressureRequest(BaseModel):
    """For a live dashboard: estimate current batting-side pressure before/after a ball."""

    current_score: int = Field(..., ge=0)
    wickets_fallen: int = Field(..., ge=0, le=10)
    legal_balls_bowled: int = Field(..., ge=0, le=120)
    target: Optional[int] = Field(None, ge=1)
    runs_this_ball: int = Field(0, ge=0, le=7)
    is_wicket: bool = False
    is_dot_ball: bool = False
    recent_dot_balls: int = Field(0, ge=0, le=12)
    recent_window_balls: int = Field(6, ge=1, le=12)
    catch_probability: Optional[float] = Field(None, ge=0, le=1)
    shot_risk_score: Optional[float] = Field(None, ge=0, le=1)
    batter_control_score: Optional[float] = Field(None, ge=0, le=1)
    conventional_run_rate: float = Field(7.5, ge=0)


class ComponentBreakdown(BaseModel):
    required_rate_pressure: float
    wicket_pressure: float
    phase_pressure: float
    target_pressure: float
    recent_dot_pressure: float
    semantic_modifier: float
    pressure_index: float


class BatterPressureResponse(BaseModel):
    batter: str
    batter_id: Optional[str]
    sample: dict[str, Any]
    raw_variables: dict[str, Any]
    derived_variables: dict[str, Any]
    components: dict[str, Any]
    final: dict[str, Any]
    interpretation: str
    warnings: list[str]
    ball_trace: Optional[list[dict[str, Any]]] = None

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional
import math

import numpy as np
import pandas as pd

from .schemas import PressureParams, LiveBallPressureRequest


def safe_div(num: float, den: float, default: float = 0.0) -> float:
    if den is None or den == 0 or pd.isna(den):
        return default
    return float(num) / float(den)


def clip01(value: Any) -> float:
    try:
        if value is None or pd.isna(value):
            return 0.0
        return float(max(0.0, min(1.0, value)))
    except Exception:
        return 0.0


def phase_from_legal_ball(ball_number: float) -> str:
    """T20 phase from legal balls bowled before/at this delivery."""
    if pd.isna(ball_number):
        return "unknown"
    b = int(ball_number)
    if b <= 36:
        return "powerplay"
    if b <= 90:
        return "middle"
    return "death"


@dataclass
class ColumnMap:
    batter: Optional[str] = None
    batter_id: Optional[str] = None
    match_id: Optional[str] = None
    innings_id: Optional[str] = None
    innings_number: Optional[str] = None
    runs_batter: Optional[str] = None
    total_runs: Optional[str] = None
    current_score: Optional[str] = None
    wickets_fallen: Optional[str] = None
    balls_bowled: Optional[str] = None
    target: Optional[str] = None
    required_run_rate: Optional[str] = None
    current_run_rate: Optional[str] = None
    is_wicket: Optional[str] = None
    is_boundary: Optional[str] = None
    is_dot_ball: Optional[str] = None
    phase: Optional[str] = None
    catch_probability: Optional[str] = None
    shot_risk: Optional[str] = None
    batter_control: Optional[str] = None
    shot_quality: Optional[str] = None
    commentary_modifier: Optional[str] = None


class PressureStabilityService:
    ALIASES = {
        "batter": ["batter", "striker", "batsman", "batter_name", "player", "player_name", "striker_name"],
        "batter_id": ["batter_id", "striker_id", "batsman_id", "player_id"],
        "match_id": ["match_id", "match"],
        "innings_id": ["innings_id", "inning_id"],
        "innings_number": ["innings_number", "inning_number", "innings"],
        "runs_batter": ["runs_batter", "batter_runs", "batsman_runs", "runs", "runs_scored"],
        "total_runs": ["total_runs", "runs_total", "delivery_total", "runs_this_ball", "target_total_runs"],
        "current_score": ["current_score", "team_score", "score", "innings_score", "cumulative_score", "cumulative_runs", "runs_so_far"],
        "wickets_fallen": ["wickets_fallen", "wickets", "team_wickets", "cumulative_wickets"],
        "balls_bowled": ["legal_balls_bowled", "balls_bowled", "ball_number_in_innings", "delivery_number", "legal_delivery_number", "ball_index"],
        "target": ["target", "target_score", "innings_target", "chase_target"],
        "required_run_rate": ["required_run_rate", "rrr", "required_rate"],
        "current_run_rate": ["current_run_rate", "crr", "run_rate"],
        "is_wicket": ["is_wicket", "wicket", "dismissal_flag", "target_is_wicket"],
        "is_boundary": ["is_boundary", "boundary", "boundary_flag"],
        "is_dot_ball": ["is_dot_ball", "dot_ball", "is_dot", "dot"],
        "phase": ["match_phase", "phase", "innings_phase"],
        "catch_probability": ["catch_probability", "catch_prob", "catch_chance_probability"],
        "shot_risk": ["shot_risk", "shot_risk_score", "risk_score"],
        "batter_control": ["batter_control_score", "batter_control", "control_score"],
        "shot_quality": ["shot_quality", "batting_shot_quality"],
        "commentary_modifier": ["pressure_modifier", "commentary_modifier", "semantic_pressure_modifier"],
    }

    def __init__(self, params: PressureParams):
        self.params = params

    @staticmethod
    def read_dataset(data_url: str) -> pd.DataFrame:
        return pd.read_csv(data_url)

    def _find_col(self, df: pd.DataFrame, key: str) -> Optional[str]:
        normalized = {c.lower().strip(): c for c in df.columns}
        for candidate in self.ALIASES[key]:
            if candidate.lower() in normalized:
                return normalized[candidate.lower()]
        return None

    def resolve_columns(self, df: pd.DataFrame) -> ColumnMap:
        kwargs = {key: self._find_col(df, key) for key in self.ALIASES}
        return ColumnMap(**kwargs)

    def _group_cols(self, cmap: ColumnMap) -> list[str]:
        cols = []
        if cmap.match_id:
            cols.append(cmap.match_id)
        if cmap.innings_id:
            cols.append(cmap.innings_id)
        elif cmap.innings_number:
            cols.append(cmap.innings_number)
        return cols

    def prepare_ball_features(self, df: pd.DataFrame) -> tuple[pd.DataFrame, ColumnMap, list[str]]:
        df = df.copy()
        cmap = self.resolve_columns(df)
        warnings: list[str] = []

        if cmap.batter is None and cmap.batter_id is None:
            raise ValueError("Dataset must contain a batter/striker/player column or a batter_id/player_id column.")

        group_cols = self._group_cols(cmap)
        if not group_cols:
            warnings.append("No match/innings grouping columns found; pressure deltas are calculated on full CSV order.")
            df["_group_key"] = 1
            group_cols = ["_group_key"]

        # Outcome columns
        df["_runs_batter"] = pd.to_numeric(df[cmap.runs_batter], errors="coerce").fillna(0) if cmap.runs_batter else 0
        df["_total_runs"] = pd.to_numeric(df[cmap.total_runs], errors="coerce").fillna(df["_runs_batter"]) if cmap.total_runs else df["_runs_batter"]
        df["_is_wicket"] = pd.to_numeric(df[cmap.is_wicket], errors="coerce").fillna(0).clip(0, 1) if cmap.is_wicket else 0
        df["_is_dot_ball"] = pd.to_numeric(df[cmap.is_dot_ball], errors="coerce").fillna(0).clip(0, 1) if cmap.is_dot_ball else (df["_total_runs"] == 0).astype(int)
        df["_is_boundary"] = pd.to_numeric(df[cmap.is_boundary], errors="coerce").fillna(0).clip(0, 1) if cmap.is_boundary else (df["_runs_batter"].isin([4, 6])).astype(int)

        # State columns. If missing, derive defensively from delivery order.
        if cmap.balls_bowled:
            df["_balls_bowled"] = pd.to_numeric(df[cmap.balls_bowled], errors="coerce")
        else:
            df["_balls_bowled"] = df.groupby(group_cols).cumcount() + 1
            warnings.append("No legal balls column found; using CSV row order as ball number.")

        if cmap.current_score:
            df["_current_score"] = pd.to_numeric(df[cmap.current_score], errors="coerce")
        else:
            df["_current_score"] = df.groupby(group_cols)["_total_runs"].cumsum()
            warnings.append("No current_score column found; deriving cumulative score from total_runs.")

        if cmap.wickets_fallen:
            df["_wickets_fallen"] = pd.to_numeric(df[cmap.wickets_fallen], errors="coerce")
        else:
            df["_wickets_fallen"] = df.groupby(group_cols)["_is_wicket"].cumsum()
            warnings.append("No wickets_fallen column found; deriving cumulative wickets from wicket flags.")

        if cmap.target:
            df["_target"] = pd.to_numeric(df[cmap.target], errors="coerce")
        else:
            df["_target"] = np.nan

        if cmap.current_run_rate:
            df["_crr"] = pd.to_numeric(df[cmap.current_run_rate], errors="coerce")
        else:
            df["_crr"] = df.apply(lambda r: safe_div(r["_current_score"] * 6, max(r["_balls_bowled"], 1)), axis=1)

        if cmap.required_run_rate:
            df["_rrr"] = pd.to_numeric(df[cmap.required_run_rate], errors="coerce")
        else:
            runs_needed = df["_target"] - df["_current_score"]
            balls_remaining = (120 - df["_balls_bowled"]).clip(lower=1)
            df["_rrr"] = np.where(df["_target"].notna(), (runs_needed.clip(lower=0) * 6) / balls_remaining, np.nan)

        if cmap.phase:
            df["_phase"] = df[cmap.phase].astype(str).str.lower()
        else:
            df["_phase"] = df["_balls_bowled"].apply(phase_from_legal_ball)

        # Optional semantic columns from commentary/shot APIs.
        df["_catch_probability"] = pd.to_numeric(df[cmap.catch_probability], errors="coerce").fillna(0) if cmap.catch_probability else 0
        df["_shot_risk"] = pd.to_numeric(df[cmap.shot_risk], errors="coerce").fillna(0) if cmap.shot_risk else 0
        df["_batter_control"] = pd.to_numeric(df[cmap.batter_control], errors="coerce") if cmap.batter_control else np.nan
        df["_shot_quality"] = pd.to_numeric(df[cmap.shot_quality], errors="coerce") if cmap.shot_quality else np.nan
        df["_commentary_modifier_input"] = pd.to_numeric(df[cmap.commentary_modifier], errors="coerce").fillna(0) if cmap.commentary_modifier else 0

        # Recent dot pressure should use previous balls, not the current ball only.
        recent_window = self.params.recent_window_balls
        df["_recent_dot_rate"] = (
            df.groupby(group_cols)["_is_dot_ball"]
            .transform(lambda s: s.shift(1).rolling(recent_window, min_periods=1).mean())
            .fillna(0)
        )

        # Components: team pressure + semantic batter-event pressure.
        df["required_rate_pressure"] = df.apply(self._required_rate_pressure, axis=1)
        df["wicket_pressure"] = (df["_wickets_fallen"] / 7.0).clip(0, 1)
        df["phase_pressure"] = df["_phase"].map({"powerplay": 0.20, "middle": 0.45, "middle overs": 0.45, "death": 0.85, "death overs": 0.85}).fillna(0.40)
        df["target_pressure"] = df.apply(self._target_pressure, axis=1)
        df["recent_dot_pressure"] = df["_recent_dot_rate"].clip(0, 1)
        df["semantic_modifier"] = df.apply(self._semantic_modifier, axis=1)

        df["pressure_index"] = (
            0.30 * df["required_rate_pressure"]
            + 0.25 * df["wicket_pressure"]
            + 0.20 * df["phase_pressure"]
            + 0.15 * df["target_pressure"]
            + 0.10 * df["recent_dot_pressure"]
            + df["semantic_modifier"]
        ).clip(0, 1)

        df["pressure_delta"] = df.groupby(group_cols)["pressure_index"].diff().fillna(0)
        df["next_pressure_index"] = df.groupby(group_cols)["pressure_index"].shift(-1)
        df["next_pressure_delta"] = (df["next_pressure_index"] - df["pressure_index"]).fillna(0)
        df["pressure_relief"] = (-df["next_pressure_delta"] / 0.25).apply(clip01)
        df["is_pressure_ball"] = (
            (df["pressure_index"] >= self.params.pressure_cutoff)
            | ((df["_rrr"].fillna(0) >= self.params.high_required_run_rate) & (df["_wickets_fallen"] >= self.params.high_wicket_count))
        )
        return df, cmap, warnings

    def _required_rate_pressure(self, row: pd.Series) -> float:
        rrr = row.get("_rrr", np.nan)
        crr = row.get("_crr", np.nan)
        if not pd.isna(rrr) and rrr > 0:
            gap_pressure = safe_div(max(rrr - crr, 0), max(rrr, 1), 0)
            high_rrr_pressure = safe_div(max(rrr - 6.0, 0), 8.0, 0)
            return clip01(0.60 * gap_pressure + 0.40 * high_rrr_pressure)
        return clip01(safe_div(max(self.params.conventional_run_rate - crr, 0), max(self.params.conventional_run_rate, 1), 0))

    def _target_pressure(self, row: pd.Series) -> float:
        target = row.get("_target", np.nan)
        if pd.isna(target):
            return 0.35 if row.get("_phase") == "death" else 0.15
        balls_remaining = max(120 - float(row.get("_balls_bowled", 0)), 1)
        runs_needed = max(float(target) - float(row.get("_current_score", 0)), 0)
        required_per_ball = safe_div(runs_needed, balls_remaining, 0)
        late_factor = clip01((36 - balls_remaining) / 36) if balls_remaining <= 36 else 0
        return clip01(0.50 * safe_div(required_per_ball, 2.0, 0) + 0.50 * late_factor)

    def _semantic_modifier(self, row: pd.Series) -> float:
        # Positive values increase pressure. Good control can reduce the modifier.
        catch_component = 0.10 * clip01(row.get("_catch_probability", 0))
        risk_component = 0.10 * clip01(row.get("_shot_risk", 0))
        control = row.get("_batter_control", np.nan)
        if pd.isna(control):
            control_component = 0.0
        else:
            control_component = 0.08 * (1 - clip01(control)) - 0.03 * clip01(control)
        external = float(row.get("_commentary_modifier_input", 0) or 0)
        return float(max(-0.10, min(0.20, catch_component + risk_component + control_component + external)))

    def batter_pressure_stability(
        self,
        df: pd.DataFrame,
        batter: Optional[str] = None,
        batter_id: Optional[str] = None,
        include_ball_trace: bool = False,
        max_trace_rows: int = 20,
    ) -> dict[str, Any]:
        features, cmap, warnings = self.prepare_ball_features(df)

        if batter_id and cmap.batter_id:
            mask = features[cmap.batter_id].astype(str) == str(batter_id)
        elif batter and cmap.batter:
            mask = features[cmap.batter].astype(str).str.lower().str.contains(str(batter).lower(), na=False, regex=False)
        else:
            raise ValueError("Cannot filter batter because the matching batter column is missing.")

        player_df = features[mask].copy()
        if player_df.empty:
            raise ValueError("No rows found for this batter/batter_id.")

        pressure_df = player_df[player_df["is_pressure_ball"]].copy()
        total_balls = int(len(player_df))
        pressure_balls = int(len(pressure_df))

        if pressure_balls < self.params.min_pressure_balls:
            warnings.append(
                f"Only {pressure_balls} pressure balls found; interpretation is sample-sensitive. "
                f"Recommended minimum is {self.params.min_pressure_balls}."
            )

        calc_df = pressure_df if pressure_balls > 0 else player_df

        p_mean_runs = float(calc_df["_runs_batter"].mean()) if len(calc_df) else 0.0
        q_strike_rate = float(safe_div(calc_df["_runs_batter"].sum() * 100, len(calc_df), 0)) if len(calc_df) else 0.0
        r_dismissal_probability = float(safe_div(calc_df["_is_wicket"].sum(), len(calc_df), 0)) if len(calc_df) else 0.0
        s_std_runs = float(calc_df["_runs_batter"].std(ddof=0)) if len(calc_df) else 0.0
        t_participation = float(safe_div(pressure_balls, total_balls, 0))
        boundary_rate = float(safe_div(calc_df["_is_boundary"].sum(), len(calc_df), 0)) if len(calc_df) else 0.0
        avg_pressure = float(calc_df["pressure_index"].mean()) if len(calc_df) else 0.0
        avg_relief = float(calc_df["pressure_relief"].mean()) if len(calc_df) else 0.0
        avg_control = float(calc_df["_batter_control"].dropna().mean()) if calc_df["_batter_control"].notna().any() else 0.50

        coefficient_of_variation = safe_div(s_std_runs, p_mean_runs + 0.50, 0)
        cv_stability = 1 / (1 + coefficient_of_variation)
        delta_std = float(calc_df["next_pressure_delta"].std(ddof=0)) if len(calc_df) else 0.0
        delta_consistency = clip01(1 - safe_div(delta_std, 0.35, 0))
        stability_component = clip01(0.70 * cv_stability + 0.30 * delta_consistency)

        runs_score = clip01(p_mean_runs / 2.0)
        strike_rate_score = clip01(q_strike_rate / 180.0)
        survival_score = clip01(1 - r_dismissal_probability)
        boundary_score = clip01(boundary_rate / 0.25)
        effectiveness_component = clip01(
            0.30 * strike_rate_score
            + 0.25 * runs_score
            + 0.20 * survival_score
            + 0.15 * boundary_score
            + 0.10 * clip01(avg_control)
        )

        pressure_stability_index = round(100 * clip01(0.40 * stability_component + 0.45 * effectiveness_component + 0.15 * avg_relief), 2)
        label = self._label(pressure_stability_index, stability_component, effectiveness_component)
        batter_name = str(player_df[cmap.batter].iloc[0]) if cmap.batter else str(batter_id)
        resolved_batter_id = str(player_df[cmap.batter_id].iloc[0]) if cmap.batter_id else None

        response = {
            "batter": batter_name,
            "batter_id": resolved_batter_id,
            "sample": {
                "total_balls_found": total_balls,
                "pressure_balls_used": pressure_balls,
                "pressure_cutoff": self.params.pressure_cutoff,
                "data_mode": "pressure_balls" if pressure_balls > 0 else "all_batter_balls_fallback",
            },
            "raw_variables": {
                "a_runs": float(calc_df["_runs_batter"].sum()) if len(calc_df) else 0,
                "b_balls": int(len(calc_df)),
                "c_required_run_rate_mean": round(float(calc_df["_rrr"].dropna().mean()), 3) if calc_df["_rrr"].notna().any() else None,
                "d_wickets_fallen_mean": round(float(calc_df["_wickets_fallen"].mean()), 3) if len(calc_df) else 0,
                "e_dismissals": int(calc_df["_is_wicket"].sum()) if len(calc_df) else 0,
                "f_boundaries": int(calc_df["_is_boundary"].sum()) if len(calc_df) else 0,
                "g_match_phases": sorted(calc_df["_phase"].dropna().astype(str).unique().tolist()),
                "h_match_result": "not_required_for_this_index_but_can_be_joined_from_match_results_csv",
            },
            "derived_variables": {
                "p_mean_runs_under_pressure": round(p_mean_runs, 3),
                "q_strike_rate_under_pressure": round(q_strike_rate, 3),
                "r_dismissal_probability_under_pressure": round(r_dismissal_probability, 3),
                "s_standard_deviation_pressure_runs": round(s_std_runs, 3),
                "t_pressure_participation_rate": round(t_participation, 3),
                "boundary_rate_under_pressure": round(boundary_rate, 3),
                "average_pressure_index": round(avg_pressure, 3),
                "average_pressure_relief_score": round(avg_relief, 3),
                "average_batter_control_score": round(avg_control, 3),
            },
            "components": {
                "x_stability_component": round(stability_component, 3),
                "coefficient_of_variation": round(coefficient_of_variation, 3),
                "pressure_delta_consistency": round(delta_consistency, 3),
                "y_effectiveness_component": round(effectiveness_component, 3),
                "runs_score": round(runs_score, 3),
                "strike_rate_score": round(strike_rate_score, 3),
                "survival_score": round(survival_score, 3),
                "boundary_score": round(boundary_score, 3),
                "pressure_relief_component": round(avg_relief, 3),
            },
            "final": {
                "z_pressure_stability_index": pressure_stability_index,
                "label": label,
                "formula": "100 * (0.40*stability + 0.45*effectiveness + 0.15*pressure_relief)",
            },
            "interpretation": self._interpretation(batter_name, pressure_stability_index, label, stability_component, effectiveness_component, avg_relief),
            "warnings": warnings,
            "ball_trace": None,
        }

        if include_ball_trace:
            trace_cols = [
                cmap.match_id, cmap.innings_id or cmap.innings_number, cmap.batter, "_runs_batter",
                "_is_wicket", "_crr", "_rrr", "_wickets_fallen", "_phase", "pressure_index",
                "pressure_delta", "next_pressure_delta", "pressure_relief",
                "required_rate_pressure", "wicket_pressure", "phase_pressure", "target_pressure", "recent_dot_pressure", "semantic_modifier",
            ]
            trace_cols = [c for c in trace_cols if c is not None and c in features.columns]
            response["ball_trace"] = pressure_df[trace_cols].head(max_trace_rows).replace({np.nan: None}).to_dict(orient="records")

        return response

    def live_ball_pressure(self, req: LiveBallPressureRequest) -> dict[str, Any]:
        balls_remaining = max(120 - req.legal_balls_bowled, 1)
        crr = safe_div(req.current_score * 6, max(req.legal_balls_bowled, 1), 0)
        if req.target:
            runs_needed = max(req.target - req.current_score, 0)
            rrr = safe_div(runs_needed * 6, balls_remaining, 0)
        else:
            rrr = None

        pseudo = pd.Series({
            "_rrr": rrr if rrr is not None else np.nan,
            "_crr": crr,
            "_wickets_fallen": req.wickets_fallen,
            "_phase": phase_from_legal_ball(req.legal_balls_bowled),
            "_target": req.target if req.target else np.nan,
            "_current_score": req.current_score,
            "_balls_bowled": req.legal_balls_bowled,
            "_catch_probability": req.catch_probability or 0,
            "_shot_risk": req.shot_risk_score or 0,
            "_batter_control": req.batter_control_score if req.batter_control_score is not None else np.nan,
            "_commentary_modifier_input": 0,
        })
        required_rate_pressure = self._required_rate_pressure(pseudo)
        wicket_pressure = clip01(req.wickets_fallen / 7)
        phase_pressure = {"powerplay": 0.20, "middle": 0.45, "death": 0.85}.get(pseudo["_phase"], 0.40)
        target_pressure = self._target_pressure(pseudo)
        recent_dot_pressure = clip01(safe_div(req.recent_dot_balls, req.recent_window_balls, 0))
        semantic_modifier = self._semantic_modifier(pseudo)
        pressure_index = clip01(
            0.30 * required_rate_pressure
            + 0.25 * wicket_pressure
            + 0.20 * phase_pressure
            + 0.15 * target_pressure
            + 0.10 * recent_dot_pressure
            + semantic_modifier
        )
        return {
            "current_run_rate": round(crr, 3),
            "required_run_rate": round(rrr, 3) if rrr is not None else None,
            "phase": pseudo["_phase"],
            "components": {
                "required_rate_pressure": round(required_rate_pressure, 3),
                "wicket_pressure": round(wicket_pressure, 3),
                "phase_pressure": round(phase_pressure, 3),
                "target_pressure": round(target_pressure, 3),
                "recent_dot_pressure": round(recent_dot_pressure, 3),
                "semantic_modifier": round(semantic_modifier, 3),
                "pressure_index": round(pressure_index, 3),
            },
            "label": "high pressure" if pressure_index >= self.params.pressure_cutoff else "manageable pressure",
            "explanation": "Pressure rises when RRR exceeds CRR/par, wickets are lost, the innings reaches death overs, recent dots accumulate, or semantic shot-risk signals increase.",
        }

    @staticmethod
    def _label(score: float, stability: float, effectiveness: float) -> str:
        if score >= 85 and stability >= 0.70 and effectiveness >= 0.70:
            return "elite under pressure"
        if score >= 70:
            return "reliable under pressure"
        if score >= 55:
            return "steady but limited"
        if score >= 40:
            return "volatile under pressure"
        return "struggles under pressure"

    @staticmethod
    def _interpretation(name: str, score: float, label: str, stability: float, effectiveness: float, relief: float) -> str:
        stronger = "stability" if stability >= effectiveness else "effectiveness"
        weaker = "effectiveness" if stronger == "stability" else "stability"
        return (
            f"{name} scores {score}/100 and is classified as {label}. "
            f"The stronger side is {stronger}; the weaker side is {weaker}. "
            f"Pressure relief contribution is {round(relief, 3)}, which measures whether pressure tends to fall after this batter's pressure balls."
        )

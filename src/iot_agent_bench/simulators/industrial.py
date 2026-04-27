"""Industrial IoT simulator (predictive maintenance).

Exposes turbofan engine sensors (21 channels per cycle) and maintenance
actuators. Backed by NASA C-MAPSS-style trajectories.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from iot_agent_bench.config import DATA_PROCESSED


router = APIRouter(prefix="/industrial", tags=["industrial"])

_TURBOFAN: pd.DataFrame | None = None
_ENGINE_CURRENT_CYCLE: dict[int, int] = {}


def _load_turbofan() -> pd.DataFrame:
    global _TURBOFAN
    if _TURBOFAN is not None:
        return _TURBOFAN
    path = DATA_PROCESSED / "industrial" / "turbofan.parquet"
    if not path.exists():
        from iot_agent_bench.simulators.synthetic import make_synthetic_industrial_dataset
        make_synthetic_industrial_dataset(path)
    _TURBOFAN = pd.read_parquet(path)
    _initialize_current_cycles(_TURBOFAN)
    return _TURBOFAN


def _initialize_current_cycles(df: pd.DataFrame) -> None:
    """Set a deterministic 'current cycle' per engine so the fleet shows
    a realistic mix of healthy / warning / critical engines.

    Distribution (over the engine population):
      - 60% healthy   (cycle uses ~ 30-60% of full life)
      - 25% warning   (~ 60-85% of full life)
      - 15% critical  (~ 85-100% of full life)
    """
    rng = np.random.default_rng(123)
    engine_lengths = df.groupby("engine_id")["cycle"].max().to_dict()
    for eid, total in engine_lengths.items():
        u = rng.random()
        if u < 0.60:
            frac = rng.uniform(0.30, 0.60)
        elif u < 0.85:
            frac = rng.uniform(0.60, 0.85)
        else:
            frac = rng.uniform(0.85, 1.00)
        _ENGINE_CURRENT_CYCLE[int(eid)] = max(1, int(round(total * frac)))


def _current_row(df: pd.DataFrame, engine_id: int) -> pd.Series:
    """Return the engine's current-cycle row according to the boot pointer."""
    if engine_id not in _ENGINE_CURRENT_CYCLE:
        _initialize_current_cycles(df)
    cur_cycle = _ENGINE_CURRENT_CYCLE[engine_id]
    sub = df[(df["engine_id"] == engine_id) & (df["cycle"] == cur_cycle)]
    if sub.empty:
        # Fallback to nearest cycle
        sub_e = df[df["engine_id"] == engine_id]
        sub = sub_e.iloc[(sub_e["cycle"] - cur_cycle).abs().argsort()[:1]]
    return sub.iloc[0]


# ----------------------------------------------------------------------------
# Maintenance state
# ----------------------------------------------------------------------------
class _IndustrialState:
    def __init__(self) -> None:
        self.maintenance_orders: list[dict] = []
        self.alert_thresholds: dict[int, float] = {}  # engine_id -> RUL threshold
        self.action_log: list[dict] = []

    def reset(self) -> None:
        self.maintenance_orders.clear()
        self.alert_thresholds.clear()
        self.action_log.clear()


STATE = _IndustrialState()


# ----------------------------------------------------------------------------
# Schemas
# ----------------------------------------------------------------------------
class TurbofanReading(BaseModel):
    engine_id: int
    cycle: int
    op_settings: dict[str, float]
    sensors: dict[str, float]
    rul: int


class FleetSummary(BaseModel):
    n_engines: int
    n_critical: int   # RUL < 30
    n_warning: int    # 30 <= RUL < 60
    n_healthy: int    # RUL >= 60
    avg_rul: float


class MaintenanceOrder(BaseModel):
    engine_id: int
    action: Literal["inspect", "repair", "replace"]
    priority: Literal["low", "medium", "high", "critical"]
    notes: str | None = None


class MaintenanceResult(BaseModel):
    success: bool
    order_id: int
    engine_id: int
    action: str
    timestamp: str


# ----------------------------------------------------------------------------
# Endpoints
# ----------------------------------------------------------------------------
@router.get("/turbofan/{engine_id}/reading", response_model=TurbofanReading,
            summary="Read sensors for a specific engine at a given cycle")
def get_reading(engine_id: int, cycle: int | None = Query(None, description="Cycle index; default = current")):
    df = _load_turbofan()
    sub = df[df["engine_id"] == engine_id]
    if sub.empty:
        raise HTTPException(404, f"Engine {engine_id} not found")
    if cycle is None:
        row = _current_row(df, engine_id)
    else:
        sub_c = sub[sub["cycle"] == cycle]
        if sub_c.empty:
            raise HTTPException(404, f"Engine {engine_id} has no cycle {cycle}")
        row = sub_c.iloc[0]
    sensors = {c: float(row[c]) for c in df.columns if c.startswith("sensor_")}
    op = {c: float(row[c]) for c in df.columns if c.startswith("op_setting_")}
    return TurbofanReading(
        engine_id=int(row["engine_id"]), cycle=int(row["cycle"]),
        op_settings=op, sensors=sensors, rul=int(row["rul"]),
    )


@router.get("/turbofan/{engine_id}/history",
            summary="Return cycle-by-cycle sensor history for an engine (up to current cycle)")
def get_history(engine_id: int, last_n: int = Query(50, ge=1, le=500)):
    df = _load_turbofan()
    sub_e = df[df["engine_id"] == engine_id]
    if sub_e.empty:
        raise HTTPException(404, f"Engine {engine_id} not found")
    cur = _ENGINE_CURRENT_CYCLE.get(engine_id, int(sub_e["cycle"].max()))
    sub = sub_e[sub_e["cycle"] <= cur].tail(last_n)
    return {
        "engine_id": engine_id,
        "n_cycles": len(sub),
        "current_cycle": cur,
        "cycles": sub["cycle"].tolist(),
        "rul_history": sub["rul"].tolist(),
        # Compact sensor history: one column per sensor as a list
        "sensors": {c: sub[c].tolist() for c in sub.columns if c.startswith("sensor_")},
    }


@router.get("/turbofan/{engine_id}/rul",
            summary="Return current Remaining Useful Life estimate")
def get_rul(engine_id: int):
    df = _load_turbofan()
    sub = df[df["engine_id"] == engine_id]
    if sub.empty:
        raise HTTPException(404, f"Engine {engine_id} not found")
    row = _current_row(df, engine_id)
    rul = int(row["rul"])
    if rul < 30:
        status = "critical"
    elif rul < 60:
        status = "warning"
    else:
        status = "healthy"
    return {"engine_id": engine_id, "rul": rul, "current_cycle": int(row["cycle"]),
            "status": status}


@router.get("/turbofan/fleet/status", response_model=FleetSummary,
            summary="Aggregate health summary across the fleet")
def fleet_status():
    df = _load_turbofan()
    # Use current-cycle pointer per engine
    rows = []
    for eid in df["engine_id"].unique():
        rows.append(_current_row(df, int(eid)))
    latest = pd.DataFrame(rows)
    rul = latest["rul"]
    return FleetSummary(
        n_engines=len(latest),
        n_critical=int((rul < 30).sum()),
        n_warning=int(((rul >= 30) & (rul < 60)).sum()),
        n_healthy=int((rul >= 60).sum()),
        avg_rul=float(rul.mean()),
    )


@router.get("/turbofan/fleet/by_status",
            summary="List engines grouped by health status")
def fleet_by_status():
    df = _load_turbofan()
    rows = []
    for eid in df["engine_id"].unique():
        rows.append(_current_row(df, int(eid)))
    latest = pd.DataFrame(rows)
    return {
        "critical": latest[latest["rul"] < 30]["engine_id"].astype(int).tolist(),
        "warning":  latest[(latest["rul"] >= 30) & (latest["rul"] < 60)]["engine_id"].astype(int).tolist(),
        "healthy":  latest[latest["rul"] >= 60]["engine_id"].astype(int).tolist(),
    }


@router.post("/maintenance/schedule", response_model=MaintenanceResult,
             summary="Schedule a maintenance order for an engine")
def schedule_maintenance(order: MaintenanceOrder):
    df = _load_turbofan()
    if order.engine_id not in df["engine_id"].unique():
        raise HTTPException(404, f"Engine {order.engine_id} not found")
    order_id = len(STATE.maintenance_orders) + 1
    rec = order.model_dump() | {"order_id": order_id, "timestamp": datetime.utcnow().isoformat()}
    STATE.maintenance_orders.append(rec)
    STATE.action_log.append({"action": "schedule_maintenance", **rec})
    return MaintenanceResult(success=True, order_id=order_id, engine_id=order.engine_id,
                              action=order.action, timestamp=rec["timestamp"])


@router.post("/alert/threshold/set",
             summary="Set RUL alert threshold for an engine")
def set_alert_threshold(engine_id: int, rul_threshold: float):
    STATE.alert_thresholds[engine_id] = rul_threshold
    STATE.action_log.append({"action": "set_alert_threshold", "engine_id": engine_id,
                              "threshold": rul_threshold,
                              "timestamp": datetime.utcnow().isoformat()})
    return {"engine_id": engine_id, "threshold": rul_threshold, "set": True}


@router.get("/state", summary="Return all maintenance state (debug/eval hook)")
def get_state():
    return {
        "maintenance_orders": STATE.maintenance_orders,
        "alert_thresholds": STATE.alert_thresholds,
        "action_log": STATE.action_log,
    }


@router.post("/state/reset", summary="Reset maintenance state between tasks")
def reset_state():
    STATE.reset()
    return {"reset": True}

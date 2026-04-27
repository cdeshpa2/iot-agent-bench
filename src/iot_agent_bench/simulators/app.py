"""Main FastAPI app for the IoTAgentBench simulator.

Run with:
    uvicorn iot_agent_bench.simulators.app:app --host 127.0.0.1 --port 8765
"""
from __future__ import annotations

from fastapi import FastAPI

from iot_agent_bench.simulators.industrial import router as industrial_router
from iot_agent_bench.simulators.industrial import STATE as IND_STATE
from iot_agent_bench.simulators.smart_home import router as smart_home_router
from iot_agent_bench.simulators.smart_home import STATE as SH_STATE


app = FastAPI(
    title="IoTAgentBench Simulator",
    version="0.1.0",
    description=("Unified IoT device simulator backing the IoTAgentBench benchmark. "
                 "Exposes smart home and industrial sensors and actuators."),
)

app.include_router(smart_home_router)
app.include_router(industrial_router)


@app.get("/health", summary="Liveness check")
def health() -> dict:
    return {"status": "ok", "domains": ["smart_home", "industrial"]}


@app.get("/global/state", summary="Combined actuator state across all domains")
def combined_state() -> dict:
    return {
        "smart_home": {
            "thermostat_targets": SH_STATE.thermostat_targets,
            "lights": SH_STATE.lights,
            "locks": SH_STATE.locks,
            "action_log": SH_STATE.action_log,
        },
        "industrial": {
            "maintenance_orders": IND_STATE.maintenance_orders,
            "alert_thresholds": IND_STATE.alert_thresholds,
            "action_log": IND_STATE.action_log,
        },
    }


@app.post("/global/state/reset", summary="Reset all simulator state (between tasks)")
def reset_all() -> dict:
    SH_STATE.reset()
    IND_STATE.reset()
    return {"reset": True}

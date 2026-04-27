"""Synthetic data generators that mimic the statistical characteristics
of the real datasets. Used as a fallback when raw data is not yet downloaded,
and to provide deterministic small test fixtures.

Each generator is seeded so output is reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from iot_agent_bench.config import SEED


# ----------------------------------------------------------------------------
# Smart home: synthetic CASAS-style sensor events
# ----------------------------------------------------------------------------
SMART_HOME_ROOMS = ["kitchen", "living_room", "bedroom", "bathroom", "office", "hallway"]
SMART_HOME_DEVICES = {
    "thermostat": {"unit": "celsius", "min": 15.0, "max": 30.0, "actuatable": True},
    "light":      {"unit": "state",   "states": ["on", "off"], "actuatable": True},
    "lock":       {"unit": "state",   "states": ["locked", "unlocked"], "actuatable": True},
    "motion":     {"unit": "state",   "states": ["detected", "clear"], "actuatable": False},
    "door":       {"unit": "state",   "states": ["open", "closed"], "actuatable": False},
    "humidity":   {"unit": "percent", "min": 30.0, "max": 70.0, "actuatable": False},
    "co2":        {"unit": "ppm",     "min": 400.0, "max": 1500.0, "actuatable": False},
}
SMART_HOME_ACTIVITIES = ["sleeping", "cooking", "eating", "watching_tv", "working",
                          "leaving", "arriving", "showering"]


@dataclass
class SyntheticHome:
    home_id: str
    rooms: list[str]
    n_days: int = 7

    def sensor_events(self, rng: np.random.Generator) -> pd.DataFrame:
        """Generate a 1-week synthetic timeline of sensor events."""
        rows = []
        start = pd.Timestamp("2025-06-01 00:00:00")
        for day in range(self.n_days):
            for hour in range(24):
                ts = start + pd.Timedelta(days=day, hours=hour)
                # Temperature: sinusoidal day-night with noise
                outdoor = 18 + 6 * np.sin((hour - 6) / 24 * 2 * np.pi)
                for room in self.rooms:
                    indoor = outdoor + rng.normal(2.0, 0.5)
                    rows.append({
                        "timestamp": ts, "home_id": self.home_id, "room": room,
                        "device_type": "thermostat", "device_id": f"{room}_thermo",
                        "value": float(np.round(indoor, 1)), "unit": "celsius",
                    })
                    # Humidity
                    hum = 45 + rng.normal(0, 5)
                    rows.append({
                        "timestamp": ts, "home_id": self.home_id, "room": room,
                        "device_type": "humidity", "device_id": f"{room}_hum",
                        "value": float(np.round(np.clip(hum, 30, 70), 1)), "unit": "percent",
                    })
                    # Motion: occupancy schedule by hour
                    p_motion = self._motion_prob(room, hour)
                    motion = "detected" if rng.random() < p_motion else "clear"
                    rows.append({
                        "timestamp": ts, "home_id": self.home_id, "room": room,
                        "device_type": "motion", "device_id": f"{room}_motion",
                        "value": motion, "unit": "state",
                    })
                # Activity label: one per hour
                activity = self._activity_for_hour(hour, rng)
                rows.append({
                    "timestamp": ts, "home_id": self.home_id, "room": "any",
                    "device_type": "activity", "device_id": "activity_recognition",
                    "value": activity, "unit": "label",
                })
        return pd.DataFrame(rows)

    @staticmethod
    def _motion_prob(room: str, hour: int) -> float:
        if room == "bedroom":
            return 0.9 if hour < 7 or hour >= 22 else 0.1
        if room == "kitchen":
            return 0.8 if hour in (7, 8, 12, 13, 18, 19) else 0.2
        if room == "office":
            return 0.7 if 9 <= hour <= 17 else 0.05
        if room == "bathroom":
            return 0.5 if hour in (7, 22) else 0.1
        return 0.3

    @staticmethod
    def _activity_for_hour(hour: int, rng: np.random.Generator) -> str:
        if hour < 7 or hour >= 22:
            return "sleeping"
        if hour in (7, 8):
            return rng.choice(["showering", "eating", "cooking"])
        if hour in (12, 13):
            return rng.choice(["eating", "working"])
        if hour in (18, 19):
            return rng.choice(["cooking", "eating"])
        if 9 <= hour <= 17:
            return "working"
        return rng.choice(["watching_tv", "eating"])


# ----------------------------------------------------------------------------
# Industrial: synthetic C-MAPSS-style turbofan degradation
# ----------------------------------------------------------------------------
@dataclass
class SyntheticTurbofan:
    """Mimics C-MAPSS FD001 characteristics: 21 sensors, monotonic degradation,
    run-to-failure trajectory."""
    engine_id: int
    n_cycles: int

    def trajectory(self, rng: np.random.Generator) -> pd.DataFrame:
        """Generate sensor trajectory from healthy state to failure."""
        rows = []
        # 21 sensors with different baseline behaviors
        baselines = rng.uniform(0.5, 1.5, size=21)
        # Degradation profile: smooth monotonic increase in stress signature
        for cycle in range(1, self.n_cycles + 1):
            progress = cycle / self.n_cycles  # 0 -> 1
            degradation = progress ** 1.5  # Concave: most damage near end
            sensors = {}
            for i in range(21):
                # Each sensor has a different sensitivity to degradation
                sensitivity = (i + 1) * 0.05
                drift = degradation * sensitivity * rng.choice([-1, 1])
                noise = rng.normal(0, 0.02)
                sensors[f"sensor_{i+1}"] = float(np.round(baselines[i] + drift + noise, 4))
            row = {
                "engine_id": self.engine_id,
                "cycle": cycle,
                "op_setting_1": float(np.round(rng.uniform(-0.001, 0.001), 4)),
                "op_setting_2": float(np.round(rng.uniform(-0.001, 0.001), 4)),
                "op_setting_3": 100.0,
                "rul": max(0, self.n_cycles - cycle),
                **sensors,
            }
            rows.append(row)
        return pd.DataFrame(rows)


def make_synthetic_smart_home_dataset(out_path, n_homes: int = 3, n_days: int = 7) -> pd.DataFrame:
    """Generate a multi-home smart home dataset and save to parquet."""
    rng = np.random.default_rng(SEED)
    frames = []
    for h in range(n_homes):
        home = SyntheticHome(home_id=f"home_{h+1}", rooms=SMART_HOME_ROOMS, n_days=n_days)
        frames.append(home.sensor_events(rng))
    df = pd.concat(frames, ignore_index=True)
    # Coerce value to string for parquet compatibility (mixed dtype column).
    # A separate value_numeric column holds the float for numeric sensors.
    df["value_numeric"] = pd.to_numeric(df["value"], errors="coerce")
    df["value"] = df["value"].astype(str)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return df


def make_synthetic_industrial_dataset(out_path, n_engines: int = 50,
                                      cycle_range=(150, 300)) -> pd.DataFrame:
    """Generate a multi-engine turbofan dataset and save to parquet."""
    rng = np.random.default_rng(SEED + 1)
    frames = []
    for eid in range(1, n_engines + 1):
        n_cycles = int(rng.integers(cycle_range[0], cycle_range[1]))
        engine = SyntheticTurbofan(engine_id=eid, n_cycles=n_cycles)
        frames.append(engine.trajectory(rng))
    df = pd.concat(frames, ignore_index=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return df

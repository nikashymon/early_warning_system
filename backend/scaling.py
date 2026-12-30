from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class NumpyScaler:
    def __init__(
        self,
        imu_mean: list,
        imu_scale: list,
        rc_min: list,
        rc_max: list,
    ):
        self.imu_mean  = np.asarray(imu_mean,  dtype=np.float32)
        self.imu_scale = np.asarray(imu_scale, dtype=np.float32)
        self.rc_min    = np.asarray(rc_min,    dtype=np.float32)
        self.rc_max    = np.asarray(rc_max,    dtype=np.float32)
        self.rc_range = np.where(
            (self.rc_max - self.rc_min) == 0,
            1.0,
            (self.rc_max - self.rc_min),
        )

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        imu_dim = len(self.imu_mean)

        imu_scaled = (x[:imu_dim]  - self.imu_mean)  / self.imu_scale
        rc_scaled  = (x[imu_dim:]  - self.rc_min)    / self.rc_range

        return np.concatenate([imu_scaled, rc_scaled], axis=0)

    @classmethod
    def from_json(cls, path: str | Path) -> "NumpyScaler":
        with open(path, "r", encoding="utf-8") as f:
            p = json.load(f)
        return cls(
            imu_mean  = p["imu"]["mean"],
            imu_scale = p["imu"]["scale"],
            rc_min    = p["rc"]["min"],
            rc_max    = p["rc"]["max"],
        )
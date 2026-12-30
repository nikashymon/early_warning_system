from __future__ import annotations

import numpy as np
import pandas as pd

from backend.helper import (
    IMU_COLS,
    RC_COLS,
    FEATURE_COLS,
    prepare_inference_dataframe,
)


class TlogSensor:
    def __init__(self, path: str, feature_cols: list[str] | None = None):
        self.df = prepare_inference_dataframe(path)
        self.cols = feature_cols or FEATURE_COLS
        self.df = self.df.reset_index(drop=True)
        self.i = 0
        self.N = len(self.df)

    def read(self) -> np.ndarray:
        if self.i >= self.N:
            raise StopIteration("End of telemetry file")
        x = self.df.loc[self.i, self.cols].to_numpy(dtype=np.float32)
        self.i += 1
        return x

    @property
    def total_steps(self) -> int:
        return self.N

    @property
    def progress(self) -> float:
        return self.i / max(self.N, 1)


class BagSensor(TlogSensor):
    pass
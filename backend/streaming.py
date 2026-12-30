from __future__ import annotations

from collections import deque

import numpy as np


class SlidingWindowBuffer:
    def __init__(self, time_steps: int, num_features: int):
        self.T = time_steps
        self.F = num_features
        self.buf: deque = deque(maxlen=time_steps)

    def push(self, x_t: np.ndarray) -> None:
        self.buf.append(np.asarray(x_t, dtype=np.float32))

    def ready(self) -> bool:
        return len(self.buf) == self.T

    def window(self) -> np.ndarray:
        return np.expand_dims(np.array(self.buf, dtype=np.float32), axis=0)
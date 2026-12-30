from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import lightgbm as lgb
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from tensorflow.keras.models import load_model  # type: ignore

from backend.state import STATE
from backend.inference_live import inference_loop_live
from backend.streaming import SlidingWindowBuffer
from backend.bag_sensor import TlogSensor
from backend.scaling import NumpyScaler
from backend.schemas import CurrentStateResponse, EWSPayload, StatusResponse

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "2"

ARTIFACTS_DIR = Path("backend/artifacts")

ENCODER_PATH  = ARTIFACTS_DIR / "imu_encoder_dynamic.keras"
LGBM_H10_PATH = ARTIFACTS_DIR / "lgbm_h10.txt"
LGBM_H20_PATH = ARTIFACTS_DIR / "lgbm_h20.txt"
LGBM_H30_PATH = ARTIFACTS_DIR / "lgbm_h30.txt"
SCALING_PATH  = ARTIFACTS_DIR / "scaling_params.json"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"

DEFAULT_TLOG = Path("backend/flight.tlog")

IMU_COLS = [
    "angular_velocity.x",    "angular_velocity.y",    "angular_velocity.z",
    "linear_acceleration.x", "linear_acceleration.y", "linear_acceleration.z",
]
RC_COLS = [
    "channels_0", "channels_1", "channels_2",
    "channels_3", "channels_4", "channels_7",
]
FEATURE_COLS = IMU_COLS + RC_COLS   



@asynccontextmanager
async def lifespan(app: FastAPI):
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        STATE.meta = json.load(f)

    ts = int(STATE.meta.get("time_steps", 75))

    raw_thr = STATE.meta.get("thresholds", {})
    STATE.thresholds = {
        10: float(raw_thr.get("10", 0.38)),
        20: float(raw_thr.get("20", 0.68)),
        30: float(raw_thr.get("30", 0.45)),
    }
    raw_fthr = STATE.meta.get("flight_thresholds", {})
    STATE.flight_thresholds = {
        10: float(raw_fthr.get("10", 0.378)),
        20: float(raw_fthr.get("20", 0.40)),
        30: float(raw_fthr.get("30", 0.60)),
    }

    print(f"✅ EWS config: time_steps={ts}  thresholds={STATE.thresholds}")

    STATE.encoder = load_model(str(ENCODER_PATH), compile=False)
    STATE.encoder.trainable = False
    print(f"✅ Encoder loaded: {ENCODER_PATH.name}  input={STATE.encoder.input_shape}")

    STATE.lgbm = {
        10: lgb.Booster(model_file=str(LGBM_H10_PATH)),
        20: lgb.Booster(model_file=str(LGBM_H20_PATH)),
        30: lgb.Booster(model_file=str(LGBM_H30_PATH)),
    }
    print(f"✅ LGBM loaded: "
          f"h10={STATE.lgbm[10].num_trees()}t  "
          f"h20={STATE.lgbm[20].num_trees()}t  "
          f"h30={STATE.lgbm[30].num_trees()}t")

    STATE.scaler = NumpyScaler.from_json(SCALING_PATH)
    print("✅ NumpyScaler loaded")

    STATE.sensor   = None
    STATE.buffer   = None
    STATE.current  = None
    STATE.t        = 0
    STATE.running  = False
    STATE.clients  = set()
    STATE.samples_collected = 0
    STATE.samples_required  = ts

    asyncio.create_task(inference_loop_live(refresh_sec=0.1))
    print("✅ inference_loop_live started")

    yield
    print("🛑 EWS shutdown")



app = FastAPI(
    title="UAV EWS Inference API",
    version="2.0.0",
    description="Early Warning System — 3-horizon failure prediction (H=10/20/30s)",
    lifespan=lifespan,
)


class StartRequest(BaseModel):
    path: Optional[str] = None   



@app.post("/control/start", response_model=StatusResponse)
async def start(req: StartRequest = StartRequest()):
    if STATE.sensor is None:
        tlog_path = Path(req.path) if req.path else DEFAULT_TLOG
        if not tlog_path.exists():
            return JSONResponse(
                status_code=404,
                content={"detail": f"Файл не знайдено: {tlog_path}"},
            )

        ts = int(STATE.meta.get("time_steps", 75))

        STATE.sensor = TlogSensor(str(tlog_path), feature_cols=FEATURE_COLS)
        STATE.buffer = SlidingWindowBuffer(
            time_steps   = ts,
            num_features = len(IMU_COLS),  
        )
        STATE.t       = 0
        STATE.current = None
        STATE.samples_collected = 0
        STATE.samples_required  = ts
        print(f"✅ Sensor initialized: {tlog_path.name}  ({STATE.sensor.total_steps} steps @ 10Hz)")

    STATE.running = True
    return {"status": "running"}


@app.post("/control/pause", response_model=StatusResponse)
async def pause():
    STATE.running = False
    return {"status": "paused"}


@app.post("/control/reset", response_model=StatusResponse)
async def reset():
    STATE.running = False
    STATE.t       = 0
    STATE.current = None
    STATE.sensor  = None
    STATE.buffer  = None
    STATE.samples_collected = 0
    return {"status": "reset"}


@app.get("/state/current")
async def get_current_state():
    return {
        "running":           STATE.running,
        "t":                 STATE.t,
        "samples_collected": STATE.samples_collected,
        "samples_required":  STATE.samples_required,
        "progress":          getattr(STATE.sensor, "progress", 0.0),
        "total_steps":       getattr(STATE.sensor, "total_steps", 0),
        "thresholds":        STATE.thresholds,
        "current":           STATE.current,
    }


@app.websocket("/ws/live")
async def ws_live(ws: WebSocket):
    await ws.accept()
    STATE.clients.add(ws)
    try:
        while True:
            await asyncio.sleep(1)  
    except WebSocketDisconnect:
        STATE.clients.discard(ws)
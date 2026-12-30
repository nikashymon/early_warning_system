from __future__ import annotations

import asyncio
import traceback

import numpy as np

from backend.state import STATE
from backend.features import build_lgb_features, extract_window_features_drift

IMU_COLS = [
    "angular_velocity.x",    "angular_velocity.y",    "angular_velocity.z",
    "linear_acceleration.x", "linear_acceleration.y", "linear_acceleration.z",
]
RC_COLS = [
    "channels_0", "channels_1", "channels_2",
    "channels_3", "channels_4", "channels_7",
]
FEATURE_COLS = IMU_COLS + RC_COLS
IMU_DIM = len(IMU_COLS)   # 6


def _alert_level(p10: float, p20: float, p30: float, thr: dict) -> tuple[bool, str]:
    if p10 >= thr[10]:
        return True, "CRITICAL"
    if p20 >= thr[20]:
        return True, "WARNING"
    if p30 >= thr[30]:
        return True, "WATCH"
    return False, "OK"



async def inference_loop_live(refresh_sec: float = 0.1) -> None:
    while True:
        await asyncio.sleep(refresh_sec)

        if not STATE.running:
            continue

        try:
            try:
                x_raw = STATE.sensor.read()   # (12,) float32: IMU + RC
            except StopIteration:
                STATE.running = False
                print("ℹ️  End of telemetry file — inference stopped.")
                continue

            x_scaled = STATE.scaler.transform(x_raw)  # (12,) float32
            x_imu = x_scaled[:IMU_DIM]                # (6,)
            STATE.buffer.push(x_imu)

            STATE.samples_collected = len(STATE.buffer.buf)
            STATE.samples_required  = STATE.buffer.T

            if not STATE.buffer.ready():
                continue 
            X_win = STATE.buffer.window()            
            Z = STATE.encoder.predict(X_win, verbose=0) 
            Xfe = extract_window_features_drift(
                X_win,
                imu_idx=list(range(IMU_DIM)),
                rc_idx=[],
            )                                        
            X_lgb = np.hstack([Z, Xfe])               
            thr = STATE.thresholds                   
            p10 = float(STATE.lgbm[10].predict(X_lgb)[0])
            p20 = float(STATE.lgbm[20].predict(X_lgb)[0])
            p30 = float(STATE.lgbm[30].predict(X_lgb)[0])

            alert, level = _alert_level(p10, p20, p30, thr)

            payload = {
                "t":           STATE.t,
                "p10":         round(p10, 4),
                "p20":         round(p20, 4),
                "p30":         round(p30, 4),
                "alert":       alert,
                "alert_level": level,
                "imu_window":  X_win[0].tolist(),
            }
            async with STATE.lock:
                STATE.current = payload
                STATE.t += 1
                clients = list(STATE.clients)

            dead = []
            for ws in clients:
                try:
                    await ws.send_json(payload)
                except Exception:
                    dead.append(ws)

            if dead:
                async with STATE.lock:
                    for ws in dead:
                        STATE.clients.discard(ws)

        except Exception:
            print("🔥 ERROR in inference_loop_live:")
            traceback.print_exc()
            STATE.running = False
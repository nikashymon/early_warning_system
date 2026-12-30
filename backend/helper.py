from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

IMU_COLS = [
    "angular_velocity.x",
    "angular_velocity.y",
    "angular_velocity.z",
    "linear_acceleration.x",
    "linear_acceleration.y",
    "linear_acceleration.z",
]


RC_COLS = [
    "channels_0",  
    "channels_1", 
    "channels_2",   
    "channels_3",   
    "channels_4",   
    "channels_7",  
]

FEATURE_COLS = IMU_COLS + RC_COLS   
RESAMPLE_RULE = "100ms"            

def _parse_tlog(tlog_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    try:
        from pymavlink import mavutil
    except ImportError as e:
        raise ImportError("pymavlink не встановлено. pip install pymavlink") from e

    m = mavutil.mavlink_connection(str(tlog_path))

    imu_rows: list[dict] = []
    rc_rows:  list[dict] = []

    G = 9.80665

    while True:
        msg = m.recv_match()
        if msg is None:
            break

        t = msg.get_type()
        ts: float = msg._timestamp  

        if t == "RAW_IMU":
            imu_rows.append({
                "Time": ts,
                "angular_velocity.x":    msg.xgyro / 1000.0,
                "angular_velocity.y":    msg.ygyro / 1000.0,
                "angular_velocity.z":    msg.zgyro / 1000.0,
                "linear_acceleration.x": msg.xacc  / 1000.0 * G,
                "linear_acceleration.y": msg.yacc  / 1000.0 * G,
                "linear_acceleration.z": msg.zacc  / 1000.0 * G,
            })

        elif t == "RC_CHANNELS":
            rc_rows.append({
                "Time":       ts,
                "channels_0": msg.chan1_raw,
                "channels_1": msg.chan2_raw,
                "channels_2": msg.chan3_raw,
                "channels_3": msg.chan4_raw,
                "channels_4": msg.chan5_raw,
                "channels_7": msg.chan8_raw,
            })

    if not imu_rows:
        raise RuntimeError(f"Жодного RAW_IMU у {tlog_path.name}")
    if not rc_rows:
        raise RuntimeError(f"Жодного RC_CHANNELS у {tlog_path.name}")

    return pd.DataFrame(imu_rows), pd.DataFrame(rc_rows)

def _resample_imu_rc(df_imu: pd.DataFrame, df_rc: pd.DataFrame) -> pd.DataFrame:
    df_imu = df_imu.copy()
    df_rc  = df_rc.copy()

    df_imu["Time"] = pd.to_datetime(df_imu["Time"], unit="s")
    df_rc["Time"]  = pd.to_datetime(df_rc["Time"],  unit="s")

    df_imu = df_imu.set_index("Time").resample(RESAMPLE_RULE).mean().interpolate()
    df_rc  = df_rc.set_index("Time").resample(RESAMPLE_RULE).ffill()

    merged = df_imu.join(df_rc, how="inner").reset_index()
    return merged


def _clean_rc(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("Time").reset_index(drop=True)
    mask_valid = df[RC_COLS].notna().any(axis=1)
    if mask_valid.any():
        first_valid = int(np.argmax(mask_valid.values))
        df = df.iloc[first_valid:].copy()
    df[RC_COLS] = df[RC_COLS].ffill()
    return df.reset_index(drop=True)


def prepare_tlog_dataframe(tlog_path: str | Path) -> pd.DataFrame:
    tlog_path = Path(tlog_path)
    df_imu, df_rc = _parse_tlog(tlog_path)
    df = _resample_imu_rc(df_imu, df_rc)
    df = _clean_rc(df)

    # Залишаємо тільки потрібні колонки
    df = df[["Time"] + IMU_COLS + RC_COLS].copy()
    df["source_file"] = tlog_path.name
    return df


def prepare_bag_dataframe(bag_path: str | Path) -> pd.DataFrame:
    try:
        from bagpy import bagreader
    except ImportError as e:
        raise ImportError("bagpy не встановлено. pip install bagpy") from e

    bag_path = Path(bag_path)
    bag = bagreader(str(bag_path))
    imu_csv = bag.message_by_topic("/mavros/imu/data_raw")
    df_imu = pd.read_csv(imu_csv)[["Time"] + IMU_COLS].copy()
    rc_csv = bag.message_by_topic("/mavros/rc/in")
    rc_df_raw = pd.read_csv(rc_csv)
    rc_keep = ["Time"] + [c for c in rc_df_raw.columns if c in RC_COLS]
    df_rc = rc_df_raw[rc_keep].copy()

    df = _resample_imu_rc(df_imu, df_rc)
    df = _clean_rc(df)
    df = df[["Time"] + IMU_COLS + RC_COLS].copy()
    df["source_file"] = bag_path.name
    return df


def prepare_inference_dataframe(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if p.suffix == ".tlog":
        return prepare_tlog_dataframe(p)
    elif p.suffix == ".bag":
        return prepare_bag_dataframe(p)
    else:
        raise ValueError(f"Непідтримуваний формат файлу: {p.suffix}. Очікується .tlog або .bag")
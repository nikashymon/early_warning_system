# UAV Early Warning System (EWS)

Real-time failure prediction for unmanned aerial vehicles.
The system analyses MAVLink telemetry (.tlog) and predicts the probability of failure at three horizons: **10 s, 20 s, 30 s**.

**Pipeline:** IMU telemetry &rarr; Keras Autoencoder (latent features) &rarr; 3 &times; LightGBM classifiers &rarr; alert level (OK / WATCH / WARNING / CRITICAL).

---

## 1. Installation

Requirements: **Python 3.12**, [uv](https://docs.astral.sh/uv/) package manager.

```bash
# Clone the repository and enter it
cd AI_ews

# Initialise the project (creates pyproject.toml if missing)
uv init .

# Pin the exact Python version
uv python pin 3.12.3

# Create the virtual environment
uv venv --python 3.12.3

# Activate it
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

# Install all dependencies from pyproject.toml
uv sync
```

After `uv sync` finishes, all packages (FastAPI, Streamlit, TensorFlow, LightGBM, etc.) are installed inside `.venv/`.

---

## 2. Running the servers

The system consists of two processes: a **FastAPI backend** (inference engine) and a **Streamlit frontend** (visual dashboard). Run them in two separate terminals.

### Terminal 1 — Backend

```bash
uv run uvicorn backend.app:app --reload
```

The server starts at `http://127.0.0.1:8000`.
On startup it loads the model artifacts from `backend/artifacts/`:

- `imu_encoder_dynamic.keras` — Keras autoencoder
- `lgbm_h10.txt`, `lgbm_h20.txt`, `lgbm_h30.txt` — LightGBM models
- `scaling_params.json` — normalisation parameters
- `metadata.json` — thresholds and configuration

### Terminal 2 — Frontend

```bash
uv run streamlit run frontend/app_streamlit.py
```

The dashboard opens in the browser at `http://localhost:8501`.

---

## 3. Usage scenarios

### 3.1 Default file

The simplest scenario — uses the built-in telemetry file `backend/flight.tlog`.

1. Make sure both servers are running (see section 2).
2. Open the Streamlit dashboard in the browser.
3. In the sidebar, leave the source set to **"Default (flight.tlog)"**.
4. Press **Start**.
5. The system reads the telemetry step-by-step (10 Hz), fills the sliding window buffer (75 samples = 7.5 s), and then begins producing predictions every 0.5 s.

### 3.2 Upload a custom file

1. In the sidebar, switch the source to **"Upload file"**.
2. Use the file uploader to select a `.tlog` (MAVLink) or `.bag` (ROS) file from your computer.
3. Press **Start**.
4. The uploaded file is saved to `backend/uploads/` and the inference runs on it in the same way.

### 3.3 Controls during a session

| Button    | Action                                                                               |
|-----------|--------------------------------------------------------------------------------------|
| **Start** | Begin or resume inference from the loaded telemetry file                              |
| **Pause** | Pause inference; the current position is preserved                                   |
| **Reset** | Stop inference and discard all state; the next Start reloads the file from the beginning |

### 3.4 Reading the results

The dashboard displays:

- **Alert banner** — current risk level with all three probabilities.
- **Probability cards** — P(failure) for each horizon with delta from the previous step, threshold comparison, and a progress bar.
- **Prediction timeline** — rolling chart of P(10s), P(20s), P(30s) over time with dashed threshold lines.
- **Session statistics** — step/total, flight time, progress %, max probabilities, alert counters, and an alert distribution bar.
- **IMU telemetry** (expandable) — the current 75-sample window of normalised gyroscope and accelerometer data.
- **Alert log** (expandable) — the last 20 non-OK alerts with timestamps and probability values.

Alert levels follow a cascading rule:

| Level    | Condition         | Meaning                      |
|----------|-------------------|------------------------------|
| CRITICAL | P(10s) &ge; 0.380 | Failure expected within 10 s |
| WARNING  | P(20s) &ge; 0.680 | Failure expected within 20 s |
| WATCH    | P(30s) &ge; 0.450 | Elevated risk within 30 s    |
| OK       | None of the above | No failure predicted         |

# UAV Early Warning System (EWS)

Real-time failure prediction for unmanned aerial vehicles.
The system analyses MAVLink telemetry (.tlog) and predicts the probability of failure at three horizons: **10 s, 20 s, 30 s**.

**Pipeline:** IMU telemetry &rarr; Keras Autoencoder (latent features) &rarr; 3 &times; LightGBM classifiers &rarr; alert level (OK / WATCH / WARNING / CRITICAL).
YouTube-link: https://youtu.be/74z4mPRfHzw

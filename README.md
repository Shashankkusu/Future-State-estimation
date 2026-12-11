# Future State Estimation — Drone Tracker

Single-file drone detection, optical-flow tracking, and future trajectory prediction using YOLO, Lucas-Kanade optical flow, classical kinematic predictors, and an attention-augmented sequence-to-sequence LSTM with background continual learning.

## Features

- **Detection & Tracking (`drone_tracker.py`)**:
  - `YOLODetector` (Ultralytics YOLO, configured with `best.pt` by default).
  - `OpticalFlowTracker` (Lucas-Kanade optical flow for frame-to-frame tracking).
- **Future State Estimation**:
  - `LinearPredictor`, `ConstantAccelPredictor`, `KalmanPredictor`, and `TrajectoryLSTM` / `LSTMPredictor` (attention-augmented seq2seq LSTM).
  - Default configuration uses `PREDICTOR_TYPE = "lstm"` with `LSTM_INPUT_LEN = 180` frames and `PREDICTION_HORIZON = 60` frames.
  - `SnapshotPredictor` for frozen visual prediction markers and hit/miss tracking.
- **Online / Continual Learning**:
  - `OnlineLSTMTrainer` runs in a background thread, logging tracks to `track_log.csv` and maintaining `models/replay_buffer.pkl`.
- **Synthetic Pretraining (`train_synthetic.py`)**:
  - Generates synthetic trajectories (`hover`, `linear`, `accelerating`, `sine`, `circle`, `figure8`, `square`, `parabola`, `random_walk`) with simulated optical-flow jitter to train `TrajectoryLSTM` and save weights to `models/lstm_predictor.pt`.

## Repository Structure

> **Note:** Large binary files (`*.mp4`, `*.pt`, `*.pkl`) are stored using **Git LFS** (see `.gitattributes`).

- `drone_tracker.py` — Main tracking and future state estimation application.
- `train_synthetic.py` — Synthetic trajectory generator and pretraining script for `TrajectoryLSTM`.
- `best.pt`, `best2.pt` — YOLO detection model weights.
- `models/`
  - `lstm_predictor.pt` — Trained `TrajectoryLSTM` weights.
  - `norm_stats.json` — Normalization statistics and LSTM architecture metadata (`input_len: 180`, `output_len: 60`, `hidden_dim: 128`, `num_layers: 2`, `n_heads: 4`).
  - `replay_buffer.pkl` — Replay buffer for continual learning.
  - `lstm_predictor_backup.pt`, `track_log copy.csv` — Backups.
- `RCWS.mp4`, `1.mp4` — Input video files.
- `drone_tracker_output.mp4`, `drone_tracker_output - Copy.mp4` — Recorded tracker outputs.
- `track_log.csv` — Logged trajectory data.
- `drone_tracker_backup.py`, `drone_tracker copy.py` — Previous script backups.

## Setup

1. **Clone with Git LFS**:
   ```bash
   git lfs install
   git clone https://github.com/Shashankkusu/Future-State-estimation.git
   cd Future-State-estimation
   git lfs pull
   ```

2. **Install Python dependencies**:
   ```bash
   pip install opencv-python numpy psutil torch ultralytics
   ```

## Usage

### Run the Drone Tracker
```bash
python drone_tracker.py
```

By default, `drone_tracker.py` reads `RCWS.mp4` using `best.pt` and `models/lstm_predictor.pt`. You can adjust `VIDEO_FILE`, `MODEL_PATH`, `PREDICTOR_TYPE` (`"linear"`, `"const_accel"`, `"kalman"`, or `"lstm"`), `PREDICTION_HORIZON`, and `ONLINE_LEARNING_ENABLED` directly in the configuration section at the top of `drone_tracker.py`.

### Pretrain the LSTM on Synthetic Trajectories
```bash
python train_synthetic.py
```

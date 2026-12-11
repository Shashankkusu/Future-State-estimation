"""
drone_tracker.py  —  Single-file drone tracker with future state estimation
===========================================================================
Everything in one file:
  - LinearPredictor, ConstantAccelPredictor, KalmanPredictor
  - TrajectoryLSTM + LSTMPredictor  (attention-augmented seq2seq)
  - load_tracks / make_windows / TrajectoryDataset
  - OnlineLSTMTrainer  (background continual learning thread)
  - SnapshotPredictor  (frozen visual dot + hit/miss accounting)
  - YOLODetector + OpticalFlowTracker
  - Main tracking loop

Run:
    python drone_tracker.py
"""

# ── Suppress noisy warnings before any imports ───────────────────────────────
import warnings
warnings.filterwarnings("ignore")
import logging as _logging
_logging.getLogger("ultralytics").setLevel(_logging.ERROR)

# ── Standard library ─────────────────────────────────────────────────────────
import argparse
import csv
import math
import hashlib
import json
import os
import re
import subprocess
import threading
import time
import uuid
from collections import deque

# ── Third-party ──────────────────────────────────────────────────────────────
import cv2
import numpy as np
import psutil

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from ultralytics import YOLO
from ultralytics.utils import LOGGER as _ulo_logger
_ulo_logger.setLevel(_logging.ERROR)

# ─────────────────────────────────────────────────────────────────────────────
# TORCH AVAILABILITY
# ─────────────────────────────────────────────────────────────────────────────
TORCH_AVAILABLE = True   # torch imported above; if it fails the script exits anyway

# ═════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═════════════════════════════════════════════════════════════════════════════
_HERE = os.path.dirname(os.path.abspath(__file__))

_HERE = os.path.dirname(os.path.abspath(__file__))
VIDEO_FILE  = os.path.join(_HERE, "RCWS.mp4")
MODEL_PATH  = os.path.join(_HERE, "best.pt")

# System monitoring
sys_stats  = {"cpu": 0, "ram": 0, "gpu": 0}
perf_stats = {"cpu": [], "gpu": [], "fps": []}
RUN_DURATION = 15 * 60   # 15 minutes

# Display
WINDOW    = "Drone Tracker"
DISPLAY_W = 960
DISPLAY_H = 540

# YOLO
YOLO_CONF = 0.4
YOLO_IOU  = 0.45
YOLO_SIZE = 512

# Optical flow
MAX_CORNERS         = 100
QUALITY_LEVEL       = 0.01
MIN_DISTANCE        = 3
REDETECT_EVERY      = 1
MIN_POINTS_THRESHOLD= 5
DETECT_IDLE_EVERY   = 3

LK_PARAMS = dict(
    winSize=(11, 11),
    maxLevel=2,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
)

# Velocity control
VEL_KP_XY        = 0.002
VEL_KP_Z         = 0.003
VEL_KP_YAW       = 0.002
TARGET_AREA      = 15000
VEL_SMOOTH_ALPHA = 0.7

# Future state estimation
ENABLE_FUTURE_PREDICTION = True
PREDICTOR_TYPE    = "lstm"       # "linear" | "const_accel" | "kalman" | "lstm"
PREDICTION_HORIZON= 60
PREDICTOR_FIT_WINDOW = 10
POSITION_HISTORY_LEN = 220         # must be > LSTM_INPUT_LEN + some slack
LSTM_MODEL_PATH   = os.path.join(_HERE, "models", "lstm_predictor.pt")
LSTM_NORM_STATS_PATH = os.path.join(_HERE, "models", "norm_stats.json")
LSTM_INPUT_LEN    = 180            # 180 frames (~6s) of history → predict 150 ahead (~5s)

# Track log (appended across videos)
TRACK_LOG_PATH = os.path.join(_HERE, "track_log.csv")

# Online / continual learning
ONLINE_LEARNING_ENABLED = True

# Train from meaningful prediction examples, NOT every tracked frame.
# One example = 180 input frames + 150 future frames = 330 frames.
ONLINE_INPUT_LEN   = LSTM_INPUT_LEN
ONLINE_OUTPUT_LEN  = PREDICTION_HORIZON

# Start a training job after this many newly completed prediction examples.
ONLINE_BATCH_EXAMPLES = 8
ONLINE_EPOCHS          = 100
ONLINE_LR              = 5e-5
ONLINE_PATIENCE        = 15      # stop early if val loss doesn't improve

# Persistent experience-replay memory.
REPLAY_BUFFER_PATH     = os.path.join(_HERE, "models", "replay_buffer.pkl")
REPLAY_MAX_EXAMPLES    = 1000
REPLAY_PER_CLASS_MAX   = 350

# Sampling strategy. MISS/GOOD are deliberately oversampled.
CLASS_WEIGHTS = {
    "great": 0.25,
    "good": 2.0,
    "miss": 5.0,
}
REPLAY_FRACTION = 0.50       # at least half of each training set comes from older examples
HARD_EXAMPLE_FRACTION = 0.50

# Do not repeatedly train on almost-identical sliding windows.
# The online trainer only uses completed prediction chunks from the replay buffer.

# Accuracy thresholds (pixels, 1920×1080 reference)
# Since the horizon is 150 frames (5 seconds), predicting exactly where a drone will be
# is impossible due to human inputs. These thresholds have been relaxed to realistic values.
THRESH_GREAT = 70
THRESH_GOOD  = 150


# ═════════════════════════════════════════════════════════════════════════════
# PREDICTORS
# ═════════════════════════════════════════════════════════════════════════════

class LinearPredictor:
    """Constant-velocity extrapolation."""
    def __init__(self, fit_window=5):
        self.fit_window = fit_window

    def predict(self, history: np.ndarray, horizon: int, dt: float = 1.0) -> np.ndarray:
        window = history[-self.fit_window:]
        if len(window) < 2:
            return np.tile(history[-1], (horizon, 1))
        velocity = np.diff(window, axis=0).mean(axis=0)
        last = history[-1]
        return np.array([last + velocity * dt * (i + 1) for i in range(horizon)])


class ConstantAccelPredictor:
    """Constant-acceleration extrapolation."""
    def __init__(self, fit_window=7):
        self.fit_window = fit_window

    def predict(self, history: np.ndarray, horizon: int, dt: float = 1.0) -> np.ndarray:
        window = history[-self.fit_window:]
        if len(window) < 3:
            return LinearPredictor(self.fit_window).predict(history, horizon, dt)
        vels  = np.diff(window, axis=0)
        accs  = np.diff(vels, axis=0)
        v0    = vels.mean(axis=0)
        a0    = accs.mean(axis=0)
        last  = history[-1]
        return np.array([last + v0*(i*dt) + 0.5*a0*(i*dt)**2 for i in range(1, horizon+1)])


class KalmanPredictor:
    """Discrete constant-velocity Kalman filter."""
    def __init__(self, process_noise=1.0, obs_noise=5.0):
        self.q = process_noise
        self.r = obs_noise

    def _matrices(self, dt):
        F = np.eye(4); F[0,2]=dt; F[1,3]=dt
        H = np.zeros((2,4)); H[0,0]=H[1,1]=1.0
        q=self.q; dt2=dt**2; dt3=dt**3; dt4=dt**4
        Q = q*np.array([[dt4/4,0,dt3/2,0],[0,dt4/4,0,dt3/2],
                         [dt3/2,0,dt2,0],[0,dt3/2,0,dt2]])
        R = self.r*np.eye(2)
        return F, H, Q, R

    def predict(self, history: np.ndarray, horizon: int, dt: float = 1.0) -> np.ndarray:
        if len(history) < 2:
            return np.tile(history[-1], (horizon, 1))
        F, H, Q, R = self._matrices(dt)
        x0,y0 = history[0]; x1,y1 = history[1]
        state = np.array([x0,y0,(x1-x0)/dt,(y1-y0)/dt])
        P = np.eye(4)*100.0
        for obs in history[1:]:
            state = F@state; P = F@P@F.T+Q
            S=H@P@H.T+R; K=P@H.T@np.linalg.inv(S)
            state = state+K@(obs-H@state); P=(np.eye(4)-K@H)@P
        preds=[]
        for _ in range(horizon):
            state=F@state; P=F@P@F.T+Q
            preds.append((H@state).copy())
        return np.array(preds)


# ─── LSTM model ──────────────────────────────────────────────────────────────

class TrajectoryLSTM(nn.Module):
    """
    Encoder-decoder LSTM with:
      - Delta-position (velocity) input encoding
      - Multi-head attention over encoder hidden states
      - Parallel (non-autoregressive) LSTM decoder  ← fast on GPU
      - Residual cumsum output  (predicts deltas, sums to positions)
      - Dropout + LayerNorm
    """
    def __init__(self, input_dim=2, hidden_dim=128, output_len=50,
                 num_layers=2, n_heads=4, dropout=0.4):
        super().__init__()
        self.output_len = output_len
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.input_proj  = nn.Linear(input_dim * 2, hidden_dim)
        self.encoder     = nn.LSTM(hidden_dim, hidden_dim, num_layers,
                                   batch_first=True,
                                   dropout=dropout if num_layers > 1 else 0.0)
        self.attention   = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=n_heads,
                                                  dropout=dropout, batch_first=True)
        # Positional encoding for parallel decoder
        self.pos_emb     = nn.Parameter(torch.randn(1, output_len, hidden_dim) * 0.02)
        # Parallel decoder: single LSTM call over output_len steps (no Python loop)
        self.decoder     = nn.LSTM(hidden_dim, hidden_dim, num_layers,
                                   batch_first=True,
                                   dropout=dropout if num_layers > 1 else 0.0)
        self.decoder_head= nn.Linear(hidden_dim, input_dim)
        self.dropout     = nn.Dropout(dropout)
        self.layer_norm  = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, K, D = x.shape
        # Velocity encoding
        deltas = torch.zeros_like(x)
        deltas[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
        combined_in = torch.cat([x, deltas], dim=-1)
        enc_in  = self.dropout(torch.relu(self.input_proj(combined_in)))
        enc_out, (h, c) = self.encoder(enc_in)
        # Attention: query = last encoder hidden, keys/values = all encoder outputs
        query = h[-1].unsqueeze(1)                       # (B,1,H)
        ctx, _ = self.attention(query, enc_out, enc_out) # (B,1,H)
        ctx    = self.layer_norm(ctx + query)             # residual
        # Decoder: expand context as input for all output steps at once + pos_emb
        dec_in  = ctx.expand(B, self.output_len, self.hidden_dim) + self.pos_emb
        dec_out, _ = self.decoder(dec_in, (h, c))        # (B, output_len, H)
        offset     = self.decoder_head(dec_out)          # (B, output_len, 2)
        
        # Baseline: Robust Constant Velocity Extrapolation
        # Use the median of recent frame-to-frame velocities. 
        # Median completely ignores 1-frame tracking glitches/teleports, preventing wild predictions.
        if K >= 7:
            last_vel, _ = torch.median(deltas[:, -7:, :], dim=1, keepdim=True)
        else:
            last_vel = deltas[:, -1:, :]
            
        last_pos = x[:, -1:, :]                                # (B, 1, 2)
        
        time_steps = torch.arange(1, self.output_len + 1, device=x.device, dtype=x.dtype).view(1, -1, 1)
        cv_extrap = last_pos + last_vel * time_steps
        
        return cv_extrap + offset


class LSTMPredictor:
    """Wraps TrajectoryLSTM for use as a drop-in predictor."""
    def __init__(self, model_path, input_len=15, output_len=15, device=None,
                 norm_stats=None, hidden_dim=128, num_layers=2, n_heads=4):
        self.device     = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.input_len  = input_len
        self.output_len = output_len
        self.model = TrajectoryLSTM(hidden_dim=hidden_dim, output_len=output_len,
                                     num_layers=num_layers, n_heads=n_heads).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
        self.model.eval()
        self.norm_stats = norm_stats or {"mean":[0,0],"std":[1,1]}

    def predict(self, history: np.ndarray, horizon: int = None, dt: float = 1.0) -> np.ndarray:
        horizon = horizon or self.output_len
        window  = history[-self.input_len:]
        if len(window) < self.input_len:
            pad = np.tile(window[0], (self.input_len-len(window), 1))
            window = np.vstack([pad, window])
            
        s = np.array(self.norm_stats["std"])
        origin = window[-1:]
        x = (window - origin) / (s + 1e-8)
        
        xt = torch.tensor(x, dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            pn = self.model(xt).squeeze(0).cpu().numpy()
        
        return pn * (s + 1e-8) + origin


# ═════════════════════════════════════════════════════════════════════════════
# DATA HELPERS  (previously in train_lstm.py)
# ═════════════════════════════════════════════════════════════════════════════

def load_tracks(csv_path: str):
    """Load CSV → list of (T_i, 2) arrays, one per track_id."""
    import pandas as pd
    df = pd.read_csv(csv_path)
    tracks = []
    for _, g in df.groupby("track_id"):
        g = g.sort_values("frame")
        xy = g[["x","y"]].to_numpy(dtype=np.float32)
        if len(xy) >= 5:
            tracks.append(xy)
    return tracks


def make_windows(tracks, input_len=60, output_len=50, stride=1):
    """Sliding-window samples. stride=1 → a window every frame."""
    X, Y = [], []
    for t in tracks:
        T = len(t)
        for s in range(0, T-input_len-output_len+1, stride):
            X.append(t[s:s+input_len])
            Y.append(t[s+input_len:s+input_len+output_len])
    return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32)


class TrajectoryDataset(Dataset):
    def __init__(self, X, Y, mean, std, augment=False, noise_std=1.0):
        self.X = (X-mean)/(std+1e-8)
        self.Y = (Y-mean)/(std+1e-8)
        self.augment = augment
        self.ns = noise_std/(std+1e-8)

    def __len__(self): return len(self.X)

    def __getitem__(self, idx):
        x, y = self.X[idx].copy(), self.Y[idx].copy()
        if self.augment:
            # Random scaling
            scale = np.random.uniform(0.5, 2.0)
            x *= scale
            y *= scale
            
            # Random rotation
            theta = np.random.uniform(0, 2*np.pi)
            c, s = np.cos(theta), np.sin(theta)
            R = np.array([[c, -s], [s, c]], dtype=np.float32)
            x = x @ R.T
            y = y @ R.T
            
            x += np.random.normal(0, self.ns, x.shape).astype(np.float32)
            if np.random.rand() < 0.5: x[:,0]=-x[:,0]; y[:,0]=-y[:,0]
            if np.random.rand() < 0.5: x[:,1]=-x[:,1]; y[:,1]=-y[:,1]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


# ═════════════════════════════════════════════════════════════════════════════
# EXPERIENCE REPLAY + ONLINE / CONTINUAL LSTM TRAINER
# ═════════════════════════════════════════════════════════════════════════════

class ReplayBuffer:
    """
    Persistent experience replay.

    Each item contains:
      X          : 180-frame input history
      Y          : 150-frame future trajectory
      verdict    : GREAT / GOOD / MISS
      error_px   : endpoint error
      track_id   : source track
      video_id   : which video/session this came from
      made_frame : frame where prediction was made

    The buffer is class-balanced AND video-balanced so no single video or
    class can crowd out examples from other sessions.
    """
    def __init__(self, path, max_examples=1000, per_class_max=350,
                 per_video_max=None):
        self.path = path
        self.max_examples = max_examples
        self.per_class_max = per_class_max
        # per-video cap: default to max_examples // 3 so at least 3 videos
        # always have representation.  Caller can override.
        self.per_video_max = per_video_max or max(1, max_examples // 3)
        self.items = []
        self._lock = threading.Lock()
        self._load()

    def _load(self):
        if not os.path.exists(self.path):
            return
        try:
            import pickle
            with open(self.path, "rb") as f:
                data = pickle.load(f)
            if isinstance(data, list):
                # Back-fill video_id for items saved before this feature existed
                for item in data:
                    if "video_id" not in item:
                        item["video_id"] = "legacy"
                self.items = data[-self.max_examples:]
            print(f"[REPLAY] Loaded {len(self.items)} examples from {self.path}")
        except Exception as e:
            print(f"[REPLAY] Could not load buffer ({e}) — starting empty")
            self.items = []

    def _trim(self):
        # 1. Per-class cap so GREAT cannot crowd out hard examples.
        for verdict in ("great", "good", "miss"):
            idx = [i for i, x in enumerate(self.items)
                   if x.get("verdict") == verdict]
            if len(idx) > self.per_class_max:
                remove = set(idx[:-self.per_class_max])
                self.items = [x for i, x in enumerate(self.items) if i not in remove]

        # 2. Per-video cap so one video cannot dominate memory.
        vid_ids = set(x.get("video_id", "legacy") for x in self.items)
        for vid in vid_ids:
            idx = [i for i, x in enumerate(self.items)
                   if x.get("video_id", "legacy") == vid]
            if len(idx) > self.per_video_max:
                # Keep most recent examples for this video.
                remove = set(idx[:-self.per_video_max])
                self.items = [x for i, x in enumerate(self.items) if i not in remove]

        # 3. Global cap: favour hard examples, then fill with the rest.
        if len(self.items) > self.max_examples:
            priority = {"miss": 0, "good": 1, "great": 2}
            self.items.sort(key=lambda x: (priority.get(x.get("verdict"), 3),
                                           x.get("created_at", 0)))
            hard  = [x for x in self.items if x.get("verdict") in ("miss", "good")]
            great = [x for x in self.items if x.get("verdict") == "great"]
            kept  = hard[-self.max_examples:]
            if len(kept) < self.max_examples:
                kept.extend(great[-(self.max_examples - len(kept)):])
            self.items = kept[-self.max_examples:]

    def add(self, X, Y, verdict, error_px, track_id, made_frame, video_id="unknown"):
        X = np.asarray(X, dtype=np.float32)
        Y = np.asarray(Y, dtype=np.float32)
        if X.shape != (ONLINE_INPUT_LEN, 2) or Y.shape != (ONLINE_OUTPUT_LEN, 2):
            print(f"[REPLAY] Rejecting malformed example X={X.shape}, Y={Y.shape}")
            return

        item = {
            "X": X.copy(),
            "Y": Y.copy(),
            "verdict": verdict.lower(),
            "error_px": float(error_px),
            "track_id": int(track_id),
            "video_id": str(video_id),
            "made_frame": int(made_frame),
            "created_at": time.time(),
        }
        with self._lock:
            self.items.append(item)
            self._trim()
            self._save_locked()

    def _save_locked(self):
        import pickle
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(self.items, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, self.path)

    def snapshot(self):
        with self._lock:
            return list(self.items)

    def __len__(self):
        with self._lock:
            return len(self.items)

    def counts(self):
        with self._lock:
            per_video = {}
            for x in self.items:
                vid = x.get("video_id", "legacy")
                per_video[vid] = per_video.get(vid, 0) + 1
            return {
                "great": sum(x.get("verdict") == "great" for x in self.items),
                "good":  sum(x.get("verdict") == "good"  for x in self.items),
                "miss":  sum(x.get("verdict") == "miss"  for x in self.items),
                "per_video": per_video,
            }


class OnlineLSTMTrainer:
    """
    Continual learner based on completed 330-frame prediction examples.

    Important differences from the old trainer:
      1. Never rebuilds thousands of stride=1 windows from track_log.csv.
      2. Trains on completed prediction chunks only.
      3. MISS/GOOD are oversampled; GREAT is retained at low weight.
      4. Every training run includes replay from previous videos.
      5. The model and its normalization statistics are preserved across runs.
    """
    def __init__(self, predictor_ref, model_path, stats_path, replay_buffer,
                 input_len=180, output_len=150, batch_examples=8,
                 epochs=20, lr=1e-4, patience=5):
        self.predictor_ref = predictor_ref
        self.model_path = model_path
        self.stats_path = stats_path
        self.replay_buffer = replay_buffer
        self.input_len = input_len
        self.output_len = output_len
        self.batch_examples = batch_examples
        self.epochs = epochs
        self.lr = lr
        self.patience = patience

        self.examples_at_last_train = 0
        self.is_training = False
        self.status = "idle"
        self._lock = threading.Lock()
        self._current_thread = None

    def wait_for_completion(self, timeout=300.0):
        if self._current_thread and self._current_thread.is_alive():
            print(f"\n[LSTM] Waiting up to {timeout:.0f}s for training to finish...")
            self._current_thread.join(timeout=timeout)
            if self._current_thread.is_alive():
                print("[LSTM] Warning: training did not finish in time")
            else:
                print("[LSTM] Training completed")

    def notify_new_row(self, total_rows: int):
        """No-op — this trainer triggers on completed prediction examples, not rows."""
        pass

    def notify_new_example(self):
        if not ONLINE_LEARNING_ENABLED:
            return
        if self.is_training:
            return

        n = len(self.replay_buffer)
        if n - self.examples_at_last_train >= self.batch_examples:
            self.examples_at_last_train = n
            t = threading.Thread(target=self._train_job, daemon=False, name="lstm-online")
            self._current_thread = t
            t.start()

    def _load_arch(self):
        arch = {"hidden_dim": 128, "num_layers": 2, "n_heads": 4}
        if os.path.exists(self.stats_path):
            try:
                with open(self.stats_path) as f:
                    s = json.load(f)
                for k in arch:
                    if k in s:
                        arch[k] = int(s[k])
            except Exception:
                pass
        return arch

    def _get_norm_stats(self, items):
        """
        Keep the original model's normalization fixed.
        Only create normalization statistics if none exist yet.
        """
        if os.path.exists(self.stats_path):
            try:
                with open(self.stats_path) as f:
                    s = json.load(f)
                mean = np.asarray(s["mean"], dtype=np.float32)
                std = np.asarray(s["std"], dtype=np.float32)
                if mean.shape == (2,) and std.shape == (2,):
                    return mean, np.maximum(std, 1e-6)
            except Exception:
                pass

        all_pts = np.concatenate(
            [np.concatenate([x["X"], x["Y"]], axis=0) for x in items], axis=0
        )
        mean = all_pts.mean(axis=0).astype(np.float32)
        std = np.maximum(all_pts.std(axis=0), 1e-6).astype(np.float32)
        return mean, std

    def _sample_examples(self, items):
        """
        Build a balanced training set that draws from EVERY video_id.

        Strategy:
          1. Partition items by video_id.
          2. Allocate a budget of examples to each video proportionally
             (floor, with remainder distributed round-robin), so every video
             that has examples is represented.
          3. Within each video's budget, sample with the existing class-weight
             scheme (MISS/GOOD oversampled vs GREAT).

        This guarantees that a training run never ignores frames from an older
        video just because the current video dominates the buffer.
        """
        if not items:
            return []

        rng = np.random.default_rng()

        # Group by video_id
        by_video = {}
        for x in items:
            vid = x.get("video_id", "legacy")
            by_video.setdefault(vid, []).append(x)

        n_total  = min(max(32, len(items)), 256)
        n_videos = len(by_video)
        video_list = sorted(by_video.keys())

        # Proportional budget per video (at least 1 each)
        base    = n_total // n_videos
        budgets = {v: max(1, base) for v in video_list}
        # Distribute remaining slots to largest videos
        remainder = n_total - sum(budgets.values())
        for v in sorted(video_list, key=lambda v: -len(by_video[v])):
            if remainder <= 0:
                break
            budgets[v] += 1
            remainder  -= 1

        selected = []
        for vid, budget in budgets.items():
            vid_items = by_video[vid]
            groups = {
                "miss":  [x for x in vid_items if x.get("verdict") == "miss"],
                "good":  [x for x in vid_items if x.get("verdict") == "good"],
                "great": [x for x in vid_items if x.get("verdict") == "great"],
            }
            classes = [c for c in ("miss", "good", "great") if groups[c]]
            if not classes:
                continue
            probs = np.array([CLASS_WEIGHTS[c] for c in classes], dtype=np.float64)
            probs /= probs.sum()
            for _ in range(budget):
                c = rng.choice(classes, p=probs)
                selected.append(groups[c][rng.integers(0, len(groups[c]))])

        return selected

    def _train_job(self):
        try:
            try:
                psutil.Process().nice(10)
            except Exception:
                pass

            with self._lock:
                self.is_training = True
                self.status = "loading replay"

            device = "cuda" if torch.cuda.is_available() else "cpu"
            items = self.replay_buffer.snapshot()

            if len(items) < 2:
                self.status = "waiting for examples"
                return

            counts = {
                "great": sum(x["verdict"] == "great" for x in items),
                "good": sum(x["verdict"] == "good" for x in items),
                "miss": sum(x["verdict"] == "miss" for x in items),
            }
            # Per-video counts for the log line
            per_video = {}
            for x in items:
                vid = x.get("video_id", "legacy")
                per_video[vid] = per_video.get(vid, 0) + 1

            mean, std = self._get_norm_stats(items)
            arch = self._load_arch()

            # Keep old replay + new hard examples in every training run.
            selected = self._sample_examples(items)
            if not selected:
                return

            X = np.stack([x["X"] for x in selected]).astype(np.float32)
            Y = np.stack([x["Y"] for x in selected]).astype(np.float32)

            origin = X[:, -1:, :]
            Xn = ((X - origin) / std).astype(np.float32)
            Yn = ((Y - origin) / std).astype(np.float32)

            verdict_w = np.asarray(
                [CLASS_WEIGHTS.get(x["verdict"], 1.0) for x in selected],
                dtype=np.float32
            )

            model = TrajectoryLSTM(
                hidden_dim=arch["hidden_dim"],
                output_len=self.output_len,
                num_layers=arch["num_layers"],
                n_heads=arch["n_heads"],
            ).to(device)

            # Always start from the current model when it exists.
            if os.path.exists(self.model_path):
                try:
                    model.load_state_dict(
                        torch.load(self.model_path, map_location=device, weights_only=True)
                    )
                except Exception as e:
                    print(f"[LSTM] Could not load existing weights: {e}")

            # Freeze the encoder (feature extractor), but unfreeze the decoder
            # and decoder_head so the model has enough capacity to actually learn
            # the specific physics of the new video.
            for name, param in model.named_parameters():
                if "decoder" not in name:
                    param.requires_grad = False

            opt = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=self.lr * 2,  
                weight_decay=1e-2
            )

            # Later future positions are slightly more important, but not
            # overwhelmingly so.
            time_w = torch.linspace(
                0.75, 1.25, self.output_len, device=device
            )
            time_w = time_w / time_w.mean()

            vid_summary = " ".join(f"{v}:{n}" for v, n in sorted(per_video.items()))
            print(
                f"\n[LSTM] Continual training | device={device} | "
                f"replay={len(items)} "
                f"(MISS={counts['miss']} GOOD={counts['good']} GREAT={counts['great']}) "
                f"| videos={len(per_video)} [{vid_summary}] "
                f"| sampled={len(selected)} | epochs={self.epochs} patience={self.patience}"
            )

            # ── Train / val split (80 / 20) for early stopping ───────────────
            rng_split = np.random.default_rng()
            idx_all   = np.arange(len(selected))
            rng_split.shuffle(idx_all)
            n_val   = max(1, int(len(idx_all) * 0.20))
            idx_val = idx_all[:n_val]
            idx_tr  = idx_all[n_val:]

            class OnlineAugmentDataset(Dataset):
                def __init__(self, xs, ys, ws, augment=False, noise_std=0.03):
                    self.xs = xs
                    self.ys = ys
                    self.ws = ws
                    self.augment = augment
                    self.noise_std = noise_std
                def __len__(self): return len(self.xs)
                def __getitem__(self, idx):
                    x = self.xs[idx].copy()
                    y = self.ys[idx].copy()
                    w = self.ws[idx]
                    if self.augment:
                        # Random scaling
                        scale = np.random.uniform(0.5, 2.0)
                        x *= scale
                        y *= scale
                        
                        # Random rotation
                        theta = np.random.uniform(0, 2*np.pi)
                        c, s = np.cos(theta), np.sin(theta)
                        R = np.array([[c, -s], [s, c]], dtype=np.float32)
                        x = x @ R.T
                        y = y @ R.T
                        
                        # Random translation
                        offset = np.random.normal(0, self.noise_std, (1, 2)).astype(np.float32)
                        x += offset
                        y += offset
                        
                        # Random reflection
                        if np.random.rand() < 0.5:
                            x[:,0] = -x[:,0]; y[:,0] = -y[:,0]
                        if np.random.rand() < 0.5:
                            x[:,1] = -x[:,1]; y[:,1] = -y[:,1]
                    return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32), torch.tensor(w, dtype=torch.float32)

            def make_loader(indices, shuffle, augment=False):
                xs = Xn[indices]; ys = Yn[indices]
                ws = verdict_w[indices]
                ds = OnlineAugmentDataset(xs, ys, ws, augment=augment)
                return DataLoader(ds, batch_size=min(32, len(ds)),
                                  shuffle=shuffle, drop_last=False)

            train_loader = make_loader(idx_tr, shuffle=True, augment=True)
            val_loader   = make_loader(idx_val, shuffle=False, augment=False)

            model.train()
            train_start = time.time()

            best_val_loss   = float("inf")
            patience_count  = 0
            best_state_dict = None        # keep best weights in memory

            for ep in range(self.epochs):
                # ── Train ────────────────────────────────────────────────────
                self.status = f"training {ep+1}/{self.epochs}"
                model.train()
                running = 0.0
                nb = 0

                for xb, yb, cw in train_loader:
                    xb, yb, cw = xb.to(device), yb.to(device), cw.to(device)

                    opt.zero_grad(set_to_none=True)
                    pred = model(xb)

                    frame_loss = torch.nn.functional.smooth_l1_loss(pred, yb, reduction='none').mean(dim=-1)
                    frame_loss = (frame_loss * time_w).mean(dim=-1)
                    loss = (frame_loss * cw).mean()

                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()

                    running += float(loss.item())
                    nb += 1

                    if device == "cpu":
                        time.sleep(0.005)

                train_loss = running / max(nb, 1)

                # ── Validation ───────────────────────────────────────────────
                model.eval()
                val_running = 0.0
                val_nb = 0
                with torch.no_grad():
                    for xb, yb, cw in val_loader:
                        xb, yb, cw = xb.to(device), yb.to(device), cw.to(device)
                        pred = model(xb)
                        frame_loss = torch.nn.functional.smooth_l1_loss(pred, yb, reduction='none').mean(dim=-1)
                        frame_loss = (frame_loss * time_w).mean(dim=-1)
                        loss = (frame_loss * cw).mean()
                        val_running += float(loss.item())
                        val_nb += 1
                val_loss = val_running / max(val_nb, 1)

                improved = val_loss < best_val_loss - 1e-6
                if improved:
                    best_val_loss  = val_loss
                    patience_count = 0
                    # Copy weights to CPU to avoid holding a GPU tensor
                    best_state_dict = {
                        k: v.cpu().clone() for k, v in model.state_dict().items()
                    }
                else:
                    patience_count += 1

                print(
                    f"  [LSTM ep {ep+1:>2}/{self.epochs}] "
                    f"train={train_loss:.5f}  val={val_loss:.5f}"
                    + ("  ✓ best" if improved else
                       f"  patience {patience_count}/{self.patience}")
                )

                if patience_count >= self.patience:
                    print(f"  [LSTM] Early stop at epoch {ep+1} "
                          f"(best val={best_val_loss:.5f})")
                    break

            # Restore best weights before saving
            if best_state_dict is not None:
                model.load_state_dict(
                    {k: v.to(device) for k, v in best_state_dict.items()}
                )

            total_train_time = time.time() - train_start
            print(f"[LSTM] Continual training done in {total_train_time:.1f}s")

            # Save model + FIXED normalization statistics.
            self.status = "saving..."
            os.makedirs(os.path.dirname(self.model_path), exist_ok=True)

            torch.save(model.state_dict(), self.model_path)

            stats = {
                "mean": mean.tolist(),
                "std": std.tolist(),
                "input_len": self.input_len,
                "output_len": self.output_len,
                **arch,
            }
            with open(self.stats_path, "w") as f:
                json.dump(stats, f, indent=2)

            # Hot-swap live model.
            live = self.predictor_ref.get("predictor")
            if live and isinstance(live, LSTMPredictor):
                live.model.load_state_dict(
                    torch.load(
                        self.model_path,
                        map_location=live.device,
                        weights_only=True
                    )
                )
                live.model.eval()
                live.norm_stats = {
                    "mean": mean.tolist(),
                    "std": std.tolist(),
                }
                self.status = f"updated ({len(items)} replay)"
                print(
                    f"[LSTM] Hot-swap complete — replay={len(items)}"
                )
            else:
                new_pred = LSTMPredictor(
                    self.model_path,
                    input_len=self.input_len,
                    output_len=self.output_len,
                    device=device,
                    norm_stats={
                        "mean": mean.tolist(),
                        "std": std.tolist(),
                    },
                    hidden_dim=arch["hidden_dim"],
                    num_layers=arch["num_layers"],
                    n_heads=arch["n_heads"],
                )
                self.predictor_ref["predictor"] = new_pred
                self.status = f"upgraded to LSTM ({len(items)} replay)"
                print(f"[LSTM] Upgraded to LSTM — replay={len(items)}")

        except Exception as e:
            self.status = f"error: {e}"
            print(f"\n[LSTM trainer ERROR] {e}")
        finally:
            with self._lock:
                self.is_training = False


# ═════════════════════════════════════════════════════════════════════════════
# SNAPSHOT PREDICTOR
# ═════════════════════════════════════════════════════════════════════════════

class SnapshotPredictor:
    """
    Internal:
        Run the predictor every frame so the live prediction stays current.

    Learning/evaluation:
        Start one frozen snapshot every `horizon` frames.
        At the end of those `horizon` frames, the frozen prediction is
        evaluated and the complete 180+150 example is returned.

    Thus the model can predict every frame, but it does NOT learn from every
    frame. It learns from meaningful completed 330-frame chunks.
    """
    def __init__(self, predictor, horizon, input_len):
        self.predictor = predictor
        self.horizon = horizon
        self.input_len = input_len
        self.snapshot = None

    def update(self, frame_count, position_history):
        if self.predictor is None or len(position_history) < 2:
            return None, None

        history_arr = np.asarray(position_history, dtype=np.float32)
        current_pos = history_arr[-1]

        # INTERNAL prediction: still every frame.
        latest_future = self.predictor.predict(
            history_arr, horizon=self.horizon, dt=1.0
        )

        completed = None

        # Collect actual future positions for the frozen snapshot.
        if self.snapshot and self.snapshot["active"]:
            self.snapshot["current_frame"] = frame_count
            self.snapshot["future_positions"].append(current_pos.copy())

            if frame_count >= self.snapshot["arrive_frame"]:
                # We expect exactly horizon future points. If a frame was
                # dropped, use the last available point rather than crashing.
                future = self.snapshot["future_positions"][:self.horizon]
                target = np.asarray(self.snapshot["target"], dtype=np.float32)
                
                # Check distance over the final 25% of the trajectory (e.g. frame 45-60)
                check_window = max(1, int(self.horizon * 0.25))
                if len(future) >= check_window:
                    recent_positions = np.array(future[-check_window:], dtype=np.float32)
                elif future:
                    recent_positions = np.array(future, dtype=np.float32)
                else:
                    recent_positions = np.array([current_pos], dtype=np.float32)
                    
                distances = np.linalg.norm(recent_positions - target, axis=1)
                best_idx = int(np.argmin(distances))
                err = float(distances[best_idx])
                actual_pos = recent_positions[best_idx].copy()

                verdict = (
                    "great" if err <= THRESH_GREAT else
                    "good" if err <= THRESH_GOOD else
                    "miss"
                )

                # The training target is the actual 150-frame future
                # trajectory. This is the exact 330-frame lesson:
                # 180 input + 150 future.
                y = np.asarray(future, dtype=np.float32)
                if len(y) < self.horizon:
                    # Pad only in the exceptional case of missing tracking
                    # frames; normally this is exactly 150.
                    pad = np.tile(
                        y[-1] if len(y) else current_pos,
                        (self.horizon - len(y), 1)
                    )
                    y = np.vstack([y, pad])

                completed = {
                    "input": self.snapshot["input_history"].copy(),
                    "target": y[:self.horizon].copy(),
                    "origin": self.snapshot["origin"],
                    "target_point": self.snapshot["target"],
                    "actual_pos": actual_pos.tolist(),
                    "made_frame": self.snapshot["made_frame"],
                    "arrive_frame": self.snapshot["arrive_frame"],
                    "error_px": err,
                    "verdict": verdict,
                }

                self.snapshot["error_px"] = err
                self.snapshot["actual_pos"] = actual_pos.tolist()
                self.snapshot["verdict"] = verdict
                self.snapshot["active"] = False

        # Start a new frozen learning snapshot after the previous one has
        # been evaluated. It is deliberately one snapshot per horizon.
        if self.snapshot is None or not self.snapshot["active"]:
            if len(history_arr) >= self.input_len:
                input_history = history_arr[-self.input_len:].copy()

                # latest_future is a fresh prediction made THIS frame.
                target = latest_future[self.horizon - 1]

                self.snapshot = {
                    "active": True,
                    "origin": current_pos.tolist(),
                    "target": target.tolist(),
                    "made_frame": frame_count,
                    "arrive_frame": frame_count + self.horizon,
                    "current_frame": frame_count,
                    "error_px": None,
                    "actual_pos": None,
                    "verdict": None,
                    "counted": None,
                    "input_history": input_history,
                    "future_positions": [],
                }

        return self.snapshot, completed


# ═════════════════════════════════════════════════════════════════════════════
# UTILITY
# ═════════════════════════════════════════════════════════════════════════════

def safe_avg(arr):
    return sum(arr)/len(arr) if arr else 0


def build_predictor():
    if not ENABLE_FUTURE_PREDICTION: return None
    if PREDICTOR_TYPE == "linear":     return LinearPredictor(PREDICTOR_FIT_WINDOW)
    if PREDICTOR_TYPE == "const_accel":return ConstantAccelPredictor(PREDICTOR_FIT_WINDOW)
    if PREDICTOR_TYPE == "kalman":     return KalmanPredictor()
    if PREDICTOR_TYPE == "lstm":
        if not (os.path.exists(LSTM_MODEL_PATH) and os.path.exists(LSTM_NORM_STATS_PATH)):
            print("[WARN] LSTM weights not found — falling back to Kalman (train will happen automatically)")
            return KalmanPredictor()
        try:
            with open(LSTM_NORM_STATS_PATH) as f:
                ns = json.load(f)
            pred = LSTMPredictor(LSTM_MODEL_PATH, input_len=LSTM_INPUT_LEN,
                                 output_len=PREDICTION_HORIZON, norm_stats=ns,
                                 hidden_dim=ns.get("hidden_dim",128),
                                 num_layers=ns.get("num_layers",2),
                                 n_heads=ns.get("n_heads",4))
            # Sanity-check forward pass with dummy input so we catch
            # architecture mismatches here, not mid-video
            dummy = np.random.randn(LSTM_INPUT_LEN, 2).astype(np.float32)
            _ = pred.predict(dummy, horizon=PREDICTION_HORIZON)
            print("[INFO] LSTM predictor loaded and verified OK")
            return pred
        except Exception as e:
            print(f"[WARN] Failed to load/verify LSTM ({e}) — falling back to Kalman")
            # Remove stale weights so online trainer starts fresh
            for p in (LSTM_MODEL_PATH, LSTM_NORM_STATS_PATH):
                try: os.remove(p)
                except: pass
            return KalmanPredictor()
    raise ValueError(f"Unknown PREDICTOR_TYPE: {PREDICTOR_TYPE}")


# ═════════════════════════════════════════════════════════════════════════════
# SYSTEM MONITOR  (background thread)
# ═════════════════════════════════════════════════════════════════════════════

def parse_tegrastats(line):
    for pat in [r'GR3D_FREQ\s+(\d+)%', r'GR3D.*?(\d+)%']:
        m = re.search(pat, line)
        if m: return int(m.group(1))
    return -1

def get_nvidia_smi_gpu_util():
    try:
        out = subprocess.check_output(
            ["nvidia-smi","--query-gpu=utilization.gpu","--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL).decode().strip()
        return int(out.splitlines()[0])
    except: return -1

def monitor_system():
    global sys_stats
    proc = None
    try:
        subprocess.run(["which","tegrastats"], check=True, capture_output=True)
        proc = subprocess.Popen(["tegrastats","--interval","500"],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        print("[INFO] tegrastats streaming started")
    except Exception:
        print("[WARNING] tegrastats not available → GPU monitoring disabled")
    while True:
        try:
            cpu = psutil.cpu_percent(interval=0.1)
            ram = psutil.virtual_memory().percent
            gpu = -1
            if proc and proc.stdout:
                line = proc.stdout.readline()
                if line: gpu = parse_tegrastats(line)
            elif torch.cuda.is_available():
                gpu = get_nvidia_smi_gpu_util()
            sys_stats = {"cpu":cpu,"ram":ram,"gpu":gpu}
            time.sleep(0.5)
        except Exception:
            sys_stats = {"cpu":0,"ram":0,"gpu":-1}
            time.sleep(1)


# ═════════════════════════════════════════════════════════════════════════════
# YOLO DETECTOR
# ═════════════════════════════════════════════════════════════════════════════

class YOLODetector:
    def __init__(self, model_path, conf=0.25, iou=0.45, img_size=640):
        self.model    = YOLO(model_path)
        self.conf     = conf; self.iou = iou; self.img_size = img_size
        self.is_obb   = hasattr(self.model.model,"names") and len(self.model.model.names)>0
        cuda = torch.cuda.is_available()
        if cuda:
            self.model.to("cuda")
            try: self.model.fuse()
            except: pass
        print(f"[YOLO] {model_path} | OBB:{self.is_obb} | CUDA:{cuda}")

    def detect(self, frame):
        device = 0 if torch.cuda.is_available() else "cpu"
        r = self.model.predict(frame, conf=self.conf, iou=self.iou, imgsz=self.img_size,
                               device=device, half=(device==0), verbose=False)[0]
        dets = []
        if self.is_obb and hasattr(r,"obb") and r.obb is not None:
            for box,conf,cls in zip(r.obb.xyxyxyxy.cpu().numpy(),
                                    r.obb.conf.cpu().numpy(),
                                    r.obb.cls.cpu().numpy()):
                xs,ys = box[:,0],box[:,1]
                dets.append([xs.min(),ys.min(),xs.max()-xs.min(),ys.max()-ys.min(),conf,cls])
        else:
            for box,conf,cls in zip(r.boxes.xywh.cpu().numpy(),
                                    r.boxes.conf.cpu().numpy(),
                                    r.boxes.cls.cpu().numpy()):
                cx,cy,w,h = box
                dets.append([cx-w/2,cy-h/2,w,h,conf,cls])
        return dets


# ═════════════════════════════════════════════════════════════════════════════
# OPTICAL FLOW TRACKER
# ═════════════════════════════════════════════════════════════════════════════

class OpticalFlowTracker:
    def __init__(self, max_corners=50, quality_level=0.3, min_distance=7):
        self.max_corners   = max_corners
        self.quality_level = quality_level
        self.min_distance  = min_distance
        self.points = self.prev_gray = self.bbox = None
        self.confidence = 0.0

    def init(self, frame, bbox, confidence=0.0):
        x,y,w,h = map(int, bbox)
        self.bbox = (x,y,w,h); self.confidence = confidence
        gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        mask = np.zeros_like(gray); mask[y:y+h,x:x+w]=255
        self.points = cv2.goodFeaturesToTrack(gray, mask=mask,
            maxCorners=self.max_corners, qualityLevel=self.quality_level,
            minDistance=self.min_distance, blockSize=3, useHarrisDetector=False, k=0.04)
        self.prev_gray = gray
        return self.points is not None and len(self.points)>0

    def update(self, frame):
        if self.points is None or len(self.points)==0: return False,None
        gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        new_pts,status,_ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, self.points, None, **LK_PARAMS)
        if new_pts is None or status is None: return False,None
        good = new_pts[status==1]
        if len(good) < MIN_POINTS_THRESHOLD: return False,None
        xs,ys = good[:,0],good[:,1]
        x_min,x_max = np.percentile(xs,[10,90]); y_min,y_max = np.percentile(ys,[10,90])
        p=20
        x,y = max(0,int(x_min)-p), max(0,int(y_min)-p)
        w,h = int(x_max-x_min)+2*p, int(y_max-y_min)+2*p
        self.bbox=(x,y,w,h); self.points=good.reshape(-1,1,2); self.prev_gray=gray
        return True,self.bbox

    def get_points(self): return self.points
    def get_confidence(self): return self.confidence


# ═════════════════════════════════════════════════════════════════════════════
# VELOCITY SETPOINTS
# ═════════════════════════════════════════════════════════════════════════════

def compute_velocity_setpoints(bbox, frame_shape,
                               kp_xy=VEL_KP_XY, kp_z=VEL_KP_Z,
                               kp_yaw=VEL_KP_YAW, target_area=TARGET_AREA):
    x,y,w,h = bbox; H,W = frame_shape[:2]
    cx=x+w/2; cy=y+h/2; fx=W/2; fy=H/2
    err_x=cx-fx; err_y=cy-fy
    nx=err_x/fx; ny=err_y/fy
    area=w*h; err_area=target_area-area
    vy  = np.clip(nx*kp_xy*W,-1,1)
    vz  = np.clip(-ny*kp_xy*H,-1,1)
    vx  = np.clip(err_area*kp_z/target_area,-1,1)
    yaw = np.clip(nx*kp_yaw*W,-1,1)
    return vx,vy,vz,yaw,err_x,err_y,err_area


# ═════════════════════════════════════════════════════════════════════════════
# DRAWING
# ═════════════════════════════════════════════════════════════════════════════

mouse_click_pos = None

def mouse_callback(event, x, y, flags, param):
    global mouse_click_pos
    if event == cv2.EVENT_LBUTTONDOWN:
        mouse_click_pos = (x, y)

def draw_detections(frame, dets):
    for x,y,w,h,conf,cls in dets:
        x,y,w,h = int(x),int(y),int(w),int(h)
        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,255),2)
        cv2.putText(frame,f"{conf:.2f}",(x,y-5),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,255),1)

def draw_track(frame, bbox, points, trail, confidence=0.0, color=(0,255,0)):
    x,y,w,h = map(int,bbox)
    cv2.rectangle(frame,(x,y),(x+w,y+h),color,2)
    cv2.putText(frame,f"{confidence:.2f}",(x+w+5,y+15),cv2.FONT_HERSHEY_SIMPLEX,0.6,color,2)
    if points is not None:
        for p in points:
            px,py = p.ravel()
            cv2.circle(frame,(int(px),int(py)),1,(0,255,0),-1)
    cx,cy = x+w//2,y+h//2
    cv2.circle(frame,(cx,cy),3,color,-1)
    trail.append((cx,cy))

def draw_snapshot_prediction(frame, snapshot):
    """
    PINK  while waiting (drone not arrived yet)
    GREEN on arrival if drone passed through  (error ≤ THRESH_GOOD)
    RED   on arrival if missed               (error > THRESH_GOOD)
    """
    if snapshot is None or (not snapshot["active"] and snapshot.get("error_px") is None):
        return
    origin     = tuple(map(int, snapshot["origin"]))
    # Clip target to screen bounds so the circle stays visible
    tx = max(0, min(DISPLAY_W, int(snapshot["target"][0])))
    ty = max(0, min(DISPLAY_H, int(snapshot["target"][1])))
    target     = (tx, ty)
    frames_left= snapshot["arrive_frame"] - snapshot["current_frame"]
    error_px   = snapshot.get("error_px")

    if snapshot["active"]:
        c = (180, 105, 255)                          # pink (BGR)
    elif error_px is not None and error_px <= THRESH_GOOD:
        c = (80, 220, 0)                             # green
    else:
        c = (0, 60, 255)                             # red

    # Dashed line origin → target
    dx,dy = target[0]-origin[0], target[1]-origin[1]
    dist  = max(1, int((dx**2+dy**2)**0.5))
    segs  = max(dist//12, 1)
    for i in range(segs):
        if i%2==0:
            p1=(int(origin[0]+dx*i/segs),     int(origin[1]+dy*i/segs))
            p2=(int(origin[0]+dx*(i+1)/segs), int(origin[1]+dy*(i+1)/segs))
            cv2.line(frame, p1, p2, c, 1)

    # Target dot (shrinks as countdown drops)
    r = max(8, 10+max(0,frames_left)//2)
    cv2.circle(frame, target, r+4, c, 1)
    cv2.circle(frame, target, r,   c, 2)
    cv2.circle(frame, target, 4,   c, -1)

    if snapshot["active"]:
        cv2.putText(frame, f"T-{frames_left}f",
                    (target[0]+r+5, target[1]-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)
    elif error_px is not None:
        label = ("GREAT" if error_px<=THRESH_GREAT else
                 "GOOD"  if error_px<=THRESH_GOOD  else "MISS")
        cv2.putText(frame, f"{label} {error_px:.0f}px",
                    (target[0]+12, target[1]+5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2)
        actual = tuple(map(int, snapshot["actual_pos"]))
        cv2.circle(frame, actual, 12, c, 3)
        cv2.line(frame, target, actual, c, 1)


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

def _generate_video_id(video_source) -> str:
    """
    Return a stable, unique video_id for the current session:
      - Video file  → SHA-256 of the resolved absolute path (deterministic,
                       same file always gets the same short hex ID).
      - Webcam/int  → random UUID4 (new ID every run, as desired).
    """
    if isinstance(video_source, str):
        # Resolve to a canonical path so relative/absolute variants agree
        abs_path = os.path.realpath(os.path.abspath(video_source))
        digest = hashlib.sha256(abs_path.encode()).hexdigest()[:12]
        return f"vid_{digest}"
    else:
        # Integer device index → live webcam; unique per run
        return f"cam_{uuid.uuid4().hex[:12]}"


def main():
    global mouse_click_pos

    cap = cv2.VideoCapture(VIDEO_FILE)
    if not cap.isOpened():
        print(f"ERROR: Cannot open {VIDEO_FILE}"); return

    # Stable ID: same for every open of a file; unique per webcam run
    video_id = _generate_video_id(VIDEO_FILE)
    print(f"[INFO] video_id: {video_id}")

    fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {W}x{H} @ {fps:.1f}fps | {total} frames")

    out_path = os.path.join(_HERE, "drone_tracker_output.mp4")
    fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
    out_vid  = cv2.VideoWriter(out_path, fourcc, fps, (DISPLAY_W, DISPLAY_H))
    print(f"[INFO] Output → {out_path}")

    print(f"\nCUDA: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    detector = YOLODetector(MODEL_PATH, conf=YOLO_CONF, iou=YOLO_IOU, img_size=YOLO_SIZE)

    threading.Thread(target=monitor_system, daemon=True).start()

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, DISPLAY_W, DISPLAY_H)
    
    # --- ROI Selection setup ---
    ret, first_frame = cap.read()
    roi_M = None
    if ret:
        if first_frame.shape[1]!=DISPLAY_W or first_frame.shape[0]!=DISPLAY_H:
            first_frame = cv2.resize(first_frame,(DISPLAY_W,DISPLAY_H))
        roi_points = []
        def roi_mouse_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN and len(roi_points) < 4:
                roi_points.append([x, y])
        cv2.setMouseCallback(WINDOW, roi_mouse_callback)
        print("[INFO] Please click 4 corners (Top-Left, Top-Right, Bottom-Right, Bottom-Left) to set the Area of Interest. Press 's' to skip.")
        while len(roi_points) < 4:
            disp = first_frame.copy()
            for p in roi_points:
                cv2.circle(disp, tuple(p), 5, (0, 0, 255), -1)
            if len(roi_points) > 1:
                for i in range(len(roi_points)-1):
                    cv2.line(disp, tuple(roi_points[i]), tuple(roi_points[i+1]), (0,0,255), 2)
            if len(roi_points) == 4:
                cv2.line(disp, tuple(roi_points[3]), tuple(roi_points[0]), (0,0,255), 2)
            cv2.putText(disp, "Click 4 corners for Area of Interest (TL, TR, BR, BL)", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            cv2.putText(disp, "Press 'S' to skip", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            cv2.imshow(WINDOW, disp)
            k = cv2.waitKey(30) & 0xFF
            if k == 27 or k == ord('s') or k == ord('S'):
                break
        if len(roi_points) == 4:
            pts1 = np.float32(roi_points)
            pts2 = np.float32([[0,0], [DISPLAY_W,0], [DISPLAY_W,DISPLAY_H], [0,DISPLAY_H]])
            roi_M = cv2.getPerspectiveTransform(pts1, pts2)
            print("[INFO] Area of Interest set.")
        else:
            print("[INFO] Skipped Area of Interest.")
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    # ---------------------------
    cv2.setMouseCallback(WINDOW, mouse_callback)

    # Tracker state
    tracker   = OpticalFlowTracker(MAX_CORNERS, QUALITY_LEVEL, MIN_DISTANCE)
    tracking  = False
    tracked_bbox = None
    trail     = deque(maxlen=50)
    frame_count = 0
    paused    = False
    show_dets = True
    fps_buf   = deque(maxlen=30)
    svx=svy=svz=syaw = 0.0
    start_time = time.time()

    # Prediction state
    predictor     = build_predictor()
    predictor_ref = {"predictor": predictor}
    snap_pred     = (
        SnapshotPredictor(
            predictor,
            PREDICTION_HORIZON,
            LSTM_INPUT_LEN
        ) if predictor else None
    )
    position_history = deque(maxlen=POSITION_HISTORY_LEN)
    track_id      = 0
    total_rows    = 0
    lost_frames_count = 0

    # Persistent experience replay. This survives across videos/runs.
    replay_buffer = ReplayBuffer(
        REPLAY_BUFFER_PATH,
        max_examples=REPLAY_MAX_EXAMPLES,
        per_class_max=REPLAY_PER_CLASS_MAX,
    )
    session_examples = 0

    # Accuracy counters
    acc = {"great":0, "good":0, "miss":0, "errors":[], "last_verdict":""}

    # Track log (append mode)
    log_exists = os.path.isfile(TRACK_LOG_PATH) and os.path.getsize(TRACK_LOG_PATH)>0
    log_file   = open(TRACK_LOG_PATH, "a", newline="")
    log_writer = csv.writer(log_file)
    if not log_exists:
        log_writer.writerow(["video_id","frame","timestamp","track_id","x","y"])
    else:
        try:
            import pandas as pd
            df = pd.read_csv(TRACK_LOG_PATH)
            track_id = int(df["track_id"].max())+1
            print(f"[INFO] Resuming track_id from {track_id}")
        except Exception: pass

    # Online trainer
    online_trainer = None
    if ONLINE_LEARNING_ENABLED and PREDICTOR_TYPE=="lstm":
        online_trainer = OnlineLSTMTrainer(
            predictor_ref,
            LSTM_MODEL_PATH,
            LSTM_NORM_STATS_PATH,
            replay_buffer,
            ONLINE_INPUT_LEN,
            ONLINE_OUTPUT_LEN,
            ONLINE_BATCH_EXAMPLES,
            ONLINE_EPOCHS,
            ONLINE_LR,
            ONLINE_PATIENCE,
        )
        rc = replay_buffer.counts()
        vid_summary = " ".join(f"{v}:{n}" for v, n in sorted(rc["per_video"].items()))
        print(
            f"[INFO] Online continual learning ENABLED — "
            f"train every {ONLINE_BATCH_EXAMPLES} completed examples | "
            f"replay={len(replay_buffer)} "
            f"(MISS={rc['miss']} GOOD={rc['good']} GREAT={rc['great']}) | "
            f"videos={len(rc['per_video'])} [{vid_summary}]"
        )

    print(
        f"[INFO] Predictor: {PREDICTOR_TYPE}, "
        f"horizon={PREDICTION_HORIZON}f | "
        f"learning chunks={LSTM_INPUT_LEN}+{PREDICTION_HORIZON} frames"
    )
    print(f"[INFO] Track log: {TRACK_LOG_PATH}")
    print("\nControls: D=dets  P=pause  R=reset  ESC=quit\n")

    # ── Main loop ────────────────────────────────────────────────────────────
    while True:
        t0 = time.time()

        if not paused:
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                frame_count=0; tracking=False; trail.clear()
                continue

            frame_count += 1
            if frame.shape[1]!=DISPLAY_W or frame.shape[0]!=DISPLAY_H:
                frame = cv2.resize(frame,(DISPLAY_W,DISPLAY_H))
            if roi_M is not None:
                frame = cv2.warpPerspective(frame, roi_M, (DISPLAY_W, DISPLAY_H))
            disp = frame.copy()

            # ── Auto-detect / track ──────────────────────────────────────────
            if not tracking:
                dets=[]
                if frame_count%DETECT_IDLE_EVERY==0:
                    dets = detector.detect(frame)
                if show_dets and dets:
                    draw_detections(disp, dets)

                if dets and mouse_click_pos is None:
                    best = dets[0] if len(dets)==1 else max(dets, key=lambda d:d[4])
                    x,y,w,h,conf,_ = best
                    if tracker.init(frame,(int(x),int(y),int(w),int(h)), conf):
                        tracked_bbox=(int(x),int(y),int(w),int(h))
                        tracking=True; trail.clear()
                        position_history.clear(); track_id+=1
                        lost_frames_count = 0
                        if snap_pred: snap_pred.snapshot=None
                        print(f"✓ Auto-tracking (conf={conf:.2f})")

                if mouse_click_pos:
                    mx,my=mouse_click_pos; mouse_click_pos=None
                    for x,y,w,h,conf,_ in dets:
                        if x<=mx<=x+w and y<=my<=y+h:
                            if tracker.init(frame,(int(x),int(y),int(w),int(h)),conf):
                                tracked_bbox=(int(x),int(y),int(w),int(h))
                                tracking=True; trail.clear()
                                position_history.clear(); track_id+=1
                                lost_frames_count = 0
                                if snap_pred: snap_pred.snapshot=None
                            break
            else:
                # Switch target on click
                if mouse_click_pos:
                    mx,my=mouse_click_pos; mouse_click_pos=None
                    for x,y,w,h,conf,_ in detector.detect(frame):
                        if x<=mx<=x+w and y<=my<=y+h:
                            if tracker.init(frame,(int(x),int(y),int(w),int(h)),conf):
                                tracked_bbox=(int(x),int(y),int(w),int(h))
                                trail.clear(); position_history.clear(); track_id+=1
                                lost_frames_count = 0
                                if snap_pred: snap_pred.snapshot=None
                            break

                # Periodic re-detect to correct drift
                if frame_count%REDETECT_EVERY==0:
                    dets = detector.detect(frame)
                    if len(dets)==1:
                        x,y,w,h,conf,_=dets[0]
                        if tracker.init(frame,(int(x),int(y),int(w),int(h)),conf):
                            tracked_bbox=(int(x),int(y),int(w),int(h))
                            print(f"  Re-detected single object at frame {frame_count} | {len(tracker.get_points())} points")
                    elif dets:
                        # pick detection closest to current bbox center
                        if tracked_bbox:
                            cx0=tracked_bbox[0]+tracked_bbox[2]/2
                            cy0=tracked_bbox[1]+tracked_bbox[3]/2
                            best=min(dets, key=lambda d:((d[0]+d[2]/2-cx0)**2+(d[1]+d[3]/2-cy0)**2))
                            x,y,w,h,conf,_=best
                            if tracker.init(frame,(int(x),int(y),int(w),int(h)),conf):
                                tracked_bbox=(int(x),int(y),int(w),int(h))
                                print(f"  Re-detected at frame {frame_count} | {len(tracker.get_points())} points")

                ok, bbox = tracker.update(frame)
                if ok:
                    lost_frames_count = 0
                
                # Rescue track with YOLO if optical flow fails
                if not ok:
                    dets = detector.detect(frame)
                    if dets:
                        if tracked_bbox:
                            cx0=tracked_bbox[0]+tracked_bbox[2]/2
                            cy0=tracked_bbox[1]+tracked_bbox[3]/2
                            best=min(dets, key=lambda d:((d[0]+d[2]/2-cx0)**2+(d[1]+d[3]/2-cy0)**2))
                        else:
                            best = max(dets, key=lambda d:d[4])
                        x,y,w,h,conf,_=best
                        if tracker.init(frame,(int(x),int(y),int(w),int(h)),conf):
                            bbox=(int(x),int(y),int(w),int(h))
                            ok = True
                            lost_frames_count = 0
                            
                            # Only clear history if YOLO recovered the track very far away (teleportation)
                            if tracked_bbox:
                                dist = math.hypot(x - tracked_bbox[0], y - tracked_bbox[1])
                                if dist > 100:  # 100 pixel threshold for teleportation
                                    track_id += 1
                                    position_history.clear()
                                    trail.clear()
                                    if snap_pred: snap_pred.snapshot = None
                                    print(f"  [Rescue] YOLO teleported ({dist:.0f}px) at frame {frame_count} | NEW TRACK ID")
                                else:
                                    print(f"  [Rescue] YOLO smooth recovery at frame {frame_count} | {len(tracker.get_points())} points")
                            else:
                                print(f"  [Rescue] YOLO recovered track at frame {frame_count}")

                # If YOLO also fails, rescue with PREDICTOR for up to 15 frames
                if not ok and ENABLE_FUTURE_PREDICTION:
                    active_pred = predictor_ref.get("predictor")
                    if active_pred and len(position_history) >= 2 and lost_frames_count < 15:
                        pred_pos = active_pred.predict(np.asarray(position_history, dtype=np.float32), horizon=1, dt=1.0)[0]
                        if tracked_bbox:
                            tx, ty, tw, th = tracked_bbox
                            nx = int(pred_pos[0] - tw/2.0)
                            ny = int(pred_pos[1] - th/2.0)
                            bbox = (nx, ny, tw, th)
                            if tracker.init(frame, bbox, 0.0):
                                pass
                            ok = True
                            lost_frames_count += 1
                            print(f"  [Rescue] Predictor guessed track at frame {frame_count} (lost={lost_frames_count})")

                if ok:
                    tracked_bbox = bbox
                    pts = tracker.get_points()
                    draw_track(disp, bbox, pts, trail, tracker.get_confidence())

                    tx,ty,tw,th = tracked_bbox
                    center = (tx+tw/2.0, ty+th/2.0)
                    ts     = frame_count/fps
                    position_history.append(center)
                    log_writer.writerow([video_id, frame_count, f"{ts:.4f}", track_id,
                                         f"{center[0]:.2f}", f"{center[1]:.2f}"])
                    total_rows += 1
                    if online_trainer:
                        online_trainer.notify_new_row(total_rows)

                    # Keep snap_pred in sync with hot-swapped predictor
                    active_pred = predictor_ref["predictor"]
                    if snap_pred and snap_pred.predictor is not active_pred:
                        snap_pred.predictor = active_pred

                    # Snapshot prediction + continual-learning example
                    if ENABLE_FUTURE_PREDICTION and snap_pred:
                        snapshot, completed = snap_pred.update(
                            frame_count, position_history
                        )

                        # A completed prediction is ONE training example:
                        # 180 input frames + 150 actual future frames.
                        if completed is not None:
                            err = completed["error_px"]
                            verdict = completed["verdict"]

                            acc["errors"].append(err)
                            acc[verdict] += 1
                            acc["last_verdict"] = (
                                f"{verdict.upper()} {err:.0f}px"
                            )

                            replay_buffer.add(
                                completed["input"],
                                completed["target"],
                                verdict,
                                err,
                                track_id,
                                completed["made_frame"],
                                video_id,
                            )
                            session_examples += 1

                            if online_trainer:
                                online_trainer.notify_new_example()

                            total_p = (
                                acc["great"] + acc["good"] + acc["miss"]
                            )
                            on_tgt = acc["great"] + acc["good"]
                            pct = 100.0 * on_tgt / total_p
                            avg_e = float(np.mean(acc["errors"]))

                            print(
                                f"[PRED] {acc['last_verdict']:12s} | "
                                f"G={acc['great']} OK={acc['good']} "
                                f"X={acc['miss']} "
                                f"({pct:.0f}% on-target) | avg={avg_e:.1f}px "
                                f"| replay={len(replay_buffer)}"
                            )

                        draw_snapshot_prediction(disp, snapshot)

                    # Velocity setpoints
                    rvx,rvy,rvz,ryaw,_,_,_ = compute_velocity_setpoints(tracked_bbox,frame.shape)
                    svx=VEL_SMOOTH_ALPHA*svx+(1-VEL_SMOOTH_ALPHA)*rvx
                    svy=VEL_SMOOTH_ALPHA*svy+(1-VEL_SMOOTH_ALPHA)*rvy
                    svz=VEL_SMOOTH_ALPHA*svz+(1-VEL_SMOOTH_ALPHA)*rvz
                    syaw=VEL_SMOOTH_ALPHA*syaw+(1-VEL_SMOOTH_ALPHA)*ryaw
                else:
                    print(f"\n✗ Lost track at frame {frame_count}")
                    tracking=False; trail.clear(); position_history.clear()
                    if snap_pred: snap_pred.snapshot=None
                    svx=svy=svz=syaw=0.0

            # ── HUD ─────────────────────────────────────────────────────────
            fps_buf.append(1.0/max(time.time()-t0, 0.001))
            cur_fps = float(np.mean(fps_buf))

            status = "TRACKING" if tracking else "WAITING"
            sc = (0,255,0) if tracking else (0,255,255)
            hud = f"FPS:{cur_fps:.1f} | {status}"
            if tracking and tracker.get_points() is not None:
                hud += f" | pts:{len(tracker.get_points())}"
            if ENABLE_FUTURE_PREDICTION and tracking:
                hud += f" | pred:{PREDICTOR_TYPE}+{PREDICTION_HORIZON}f"
            if online_trainer:
                hud += f" | LSTM:{online_trainer.status}"
            cv2.putText(disp, hud, (10,25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, sc, 2)

            # Accuracy line
            tp = acc["great"]+acc["good"]+acc["miss"]
            if tp > 0:
                ot  = acc["great"]+acc["good"]
                pct = 100.0*ot/tp
                avg_e = float(np.mean(acc["errors"]))
                atxt = (f"GREAT:{acc['great']} GOOD:{acc['good']} MISS:{acc['miss']} "
                        f"({pct:.0f}% on-target) avg:{avg_e:.1f}px  {acc['last_verdict']}")
                ac = (0,220,80) if pct>=60 else (0,165,255) if pct>=35 else (0,60,255)
                cv2.putText(disp, atxt, (10,50), cv2.FONT_HERSHEY_SIMPLEX, 0.48, ac, 1)

            cv2.putText(disp, "D:dets  P:pause  R:reset  ESC:quit",
                        (10,DISPLAY_H-10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200,200,200), 1)

            # Perf logging
            if frame_count%30==0 and frame_count>0:
                cpu=sys_stats["cpu"]; gpu=sys_stats["gpu"]
                print(f"[SYS] CPU:{cpu:.1f}% RAM:{sys_stats['ram']:.1f}% GPU:{gpu}% FPS:{cur_fps:.1f}")
                if gpu>=0: perf_stats["gpu"].append(gpu)
                perf_stats["cpu"].append(cpu); perf_stats["fps"].append(cur_fps)

            if time.time()-start_time >= RUN_DURATION:
                print("\n⏱ 15 minutes completed — stopping.\n"); break

        else:
            disp = frame.copy()
            cv2.putText(disp,"PAUSED",(DISPLAY_W//2-50,DISPLAY_H//2),
                        cv2.FONT_HERSHEY_SIMPLEX,1.0,(0,255,255),2)

        cv2.imshow(WINDOW, disp)
        out_vid.write(disp)

        key = cv2.waitKey(1)&0xFF
        if   key==27:                         break
        elif key in (ord('p'),ord('P')):      paused = not paused
        elif key in (ord('d'),ord('D')):      show_dets = not show_dets
        elif key in (ord('r'),ord('R')):
            tracking=False; trail.clear()
            if snap_pred: snap_pred.snapshot=None
            print("✓ Tracking reset")

    # ── Shutdown ─────────────────────────────────────────────────────────────
    cap.release(); out_vid.release(); cv2.destroyAllWindows(); log_file.close()

    if online_trainer:
        # Step 1: wait for any in-progress mid-video batch to fully complete
        if online_trainer.is_training or (online_trainer._current_thread and online_trainer._current_thread.is_alive()):
            print(f"\n[LSTM] End-of-video: waiting for in-progress batch to finish...")
            online_trainer.wait_for_completion(timeout=180.0)

        # Step 2: final pass over the persistent replay buffer.
        # This is NOT a stride=1 pass over track_log.csv.
        print(
            f"\n[LSTM] End-of-video: final replay training "
            f"({len(replay_buffer)} examples; {session_examples} new this session)..."
        )
        online_trainer.is_training = False
        ft = threading.Thread(
            target=online_trainer._train_job,
            daemon=False,
            name="lstm-final"
        )
        online_trainer._current_thread = ft
        ft.start()
        online_trainer.wait_for_completion(timeout=300.0)

    rc = replay_buffer.counts()
    print(
        f"[INFO] Replay buffer → {REPLAY_BUFFER_PATH} | "
        f"total={len(replay_buffer)} "
        f"(MISS={rc['miss']} GOOD={rc['good']} GREAT={rc['great']})"
    )
    print(f"[INFO] Track log → {TRACK_LOG_PATH}")

    # Prediction accuracy summary
    tp = acc["great"]+acc["good"]+acc["miss"]
    if tp > 0:
        ot  = acc["great"]+acc["good"]
        pct = 100.0*ot/tp
        avg_e = float(np.mean(acc["errors"]))
        print("\n" + "="*60)
        print("PREDICTION ACCURACY SUMMARY")
        print("="*60)
        print(f"  Horizon    : {PREDICTION_HORIZON} frames  ({PREDICTION_HORIZON/fps:.1f}s at {fps:.0f}fps)")
        print(f"  Predictor  : {PREDICTOR_TYPE}")
        print(f"  Total      : {tp}")
        print(f"  ✅ GREAT   : {acc['great']:3d} ({100*acc['great']/tp:.1f}%)  ≤{THRESH_GREAT}px")
        print(f"  🟡 GOOD    : {acc['good']:3d} ({100*acc['good']/tp:.1f}%)  ≤{THRESH_GOOD}px")
        print(f"  ❌ MISS    : {acc['miss']:3d} ({100*acc['miss']/tp:.1f}%)  >{THRESH_GOOD}px")
        print(f"  On-target  : {ot}/{tp}  ({pct:.1f}%)")
        print(f"  Avg error  : {avg_e:.1f}px")
        print(f"  Median     : {float(np.median(acc['errors'])):.1f}px")
        print(f"  Min/Max    : {float(np.min(acc['errors'])):.1f} / {float(np.max(acc['errors'])):.1f}px")
        print("="*60)

    # Performance summary
    elapsed = time.time()-start_time
    avg_cpu = safe_avg(perf_stats["cpu"])
    vg      = [g for g in perf_stats["gpu"] if g>=0]
    avg_gpu = safe_avg(vg) if vg else -1
    avg_fps = safe_avg(perf_stats["fps"])
    print(f"\n{'='*60}")
    print("PERFORMANCE SUMMARY")
    print(f"{'='*60}")
    print(f"  Frames : {frame_count}  |  Time : {elapsed/60:.2f}min")
    print(f"  Avg FPS: {avg_fps:.1f}  |  CPU: {avg_cpu:.1f}%  |  GPU: {f'{avg_gpu:.1f}%' if avg_gpu>=0 else 'N/A'}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
    
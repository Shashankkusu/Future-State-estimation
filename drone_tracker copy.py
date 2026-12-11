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
import json
import os
import re
import subprocess
import threading
import time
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

VIDEO_FILE  = os.path.join("RCWS.mp4")
MODEL_PATH  = os.path.join("best.pt")

# System monitoring
sys_stats  = {"cpu": 0, "ram": 0, "gpu": 0}
perf_stats = {"cpu": [], "gpu": [], "fps": []}
RUN_DURATION = 15 * 60   # 15 minutes

# Display
WINDOW    = "Drone Tracker"
DISPLAY_W = 960
DISPLAY_H = 540

# YOLO
YOLO_CONF = 0.5
YOLO_IOU  = 0.45
YOLO_SIZE = 512

# Optical flow
MAX_CORNERS         = 100
QUALITY_LEVEL       = 0.01
MIN_DISTANCE        = 3
REDETECT_EVERY      = 7
MIN_POINTS_THRESHOLD= 5
DETECT_IDLE_EVERY   = 3

LK_PARAMS = dict(
    winSize=(21, 21),
    maxLevel=3,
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
PREDICTION_HORIZON= 25
PREDICTOR_FIT_WINDOW = 10
POSITION_HISTORY_LEN = 65          # must be > LSTM_INPUT_LEN + some slack
LSTM_MODEL_PATH   = os.path.join(_HERE, "models", "lstm_predictor.pt")
LSTM_NORM_STATS_PATH = os.path.join(_HERE, "models", "norm_stats.json")
LSTM_INPUT_LEN    = 30             # 30 frames of history → predict 25 ahead

# Track log (appended across videos)
TRACK_LOG_PATH = os.path.join(_HERE, "track_log.csv")

# Online learning
ONLINE_LEARNING_ENABLED = True
ONLINE_BATCH_ROWS  = 300
ONLINE_EPOCHS      = 10
ONLINE_LR          = 2e-4
ONLINE_INPUT_LEN   = 30           # match LSTM_INPUT_LEN
ONLINE_OUTPUT_LEN  = 25

# Accuracy thresholds (pixels, 1920×1080 reference)
THRESH_GREAT = 25
THRESH_GOOD  = 60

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
      - Residual delta decoding
      - Dropout + LayerNorm
    """
    def __init__(self, input_dim=2, hidden_dim=128, output_len=15,
                 num_layers=2, n_heads=4, dropout=0.2):
        super().__init__()
        self.output_len = output_len
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.input_proj  = nn.Linear(input_dim, hidden_dim)
        self.encoder     = nn.LSTM(hidden_dim, hidden_dim, num_layers,
                                   batch_first=True,
                                   dropout=dropout if num_layers > 1 else 0.0)
        self.attention   = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=n_heads,
                                                  dropout=dropout, batch_first=True)
        self.decoder_cell= nn.LSTMCell(hidden_dim + input_dim, hidden_dim)
        self.decoder_head= nn.Linear(hidden_dim, input_dim)
        self.dropout     = nn.Dropout(dropout)
        self.layer_norm  = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, K, D = x.shape
        deltas = torch.zeros_like(x)
        deltas[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
        enc_in = self.dropout(torch.relu(self.input_proj(deltas)))
        enc_out, (h, c) = self.encoder(enc_in)
        h_dec = h[-1]; c_dec = c[-1]
        dec_pos = x[:, -1, :]
        outputs = []
        for _ in range(self.output_len):
            query = h_dec.unsqueeze(1)
            ctx, _ = self.attention(query, enc_out, enc_out)
            ctx = self.layer_norm(ctx.squeeze(1) + h_dec)
            dec_in = torch.cat([ctx, dec_pos], dim=-1)
            h_dec, c_dec = self.decoder_cell(dec_in, (h_dec, c_dec))
            delta_out = self.decoder_head(h_dec)
            dec_pos = dec_pos + delta_out
            outputs.append(dec_pos)
        return torch.stack(outputs, dim=1)


class LSTMPredictor:
    """Wraps TrajectoryLSTM for use as a drop-in predictor."""
    def __init__(self, model_path, input_len=15, output_len=15, device="cpu",
                 norm_stats=None, hidden_dim=128, num_layers=2, n_heads=4):
        self.device     = device
        self.input_len  = input_len
        self.output_len = output_len
        self.model = TrajectoryLSTM(hidden_dim=hidden_dim, output_len=output_len,
                                     num_layers=num_layers, n_heads=n_heads).to(device)
        self.model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        self.model.eval()
        self.norm_stats = norm_stats or {"mean":[0,0],"std":[1,1]}

    def _norm(self, a):
        m=np.array(self.norm_stats["mean"]); s=np.array(self.norm_stats["std"])
        return (a-m)/(s+1e-8)

    def _denorm(self, a):
        m=np.array(self.norm_stats["mean"]); s=np.array(self.norm_stats["std"])
        return a*(s+1e-8)+m

    def predict(self, history: np.ndarray, horizon: int = None, dt: float = 1.0) -> np.ndarray:
        horizon = horizon or self.output_len
        window  = history[-self.input_len:]
        if len(window) < self.input_len:
            pad = np.tile(window[0], (self.input_len-len(window), 1))
            window = np.vstack([pad, window])
        x  = self._norm(window)
        xt = torch.tensor(x, dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            pn = self.model(xt).squeeze(0).cpu().numpy()
        return self._denorm(pn)[:horizon]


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


def make_windows(tracks, input_len=30, output_len=25, stride=1):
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
            x += np.random.normal(0, self.ns, x.shape).astype(np.float32)
            if np.random.rand() < 0.5: x[:,0]=-x[:,0]; y[:,0]=-y[:,0]
            if np.random.rand() < 0.5: x[:,1]=-x[:,1]; y[:,1]=-y[:,1]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


# ═════════════════════════════════════════════════════════════════════════════
# ONLINE / CONTINUAL LSTM TRAINER
# ═════════════════════════════════════════════════════════════════════════════

class OnlineLSTMTrainer:
    """
    Background daemon thread.
    Every ONLINE_BATCH_ROWS new rows → train for ONLINE_EPOCHS epochs → hot-swap weights.
    """
    def __init__(self, predictor_ref, model_path, stats_path,
                 input_len=15, output_len=15, batch_rows=300, epochs=10, lr=2e-4):
        self.predictor_ref   = predictor_ref
        self.model_path      = model_path
        self.stats_path      = stats_path
        self.input_len       = input_len
        self.output_len      = output_len
        self.batch_rows      = batch_rows
        self.epochs          = epochs
        self.lr              = lr
        self.rows_at_last_train = 0
        self.is_training     = False
        self.status          = "idle"
        self._lock           = threading.Lock()
        self._current_thread = None

    def wait_for_completion(self, timeout=180.0):
        if self._current_thread and self._current_thread.is_alive():
            print(f"\n[LSTM] Waiting up to {timeout:.0f}s for training to finish...")
            self._current_thread.join(timeout=timeout)
            if self._current_thread.is_alive():
                print("[LSTM] Warning: training did not finish in time")
            else:
                print("[LSTM] Training completed — weights saved cleanly")

    def notify_new_row(self, total_rows: int):
        if not ONLINE_LEARNING_ENABLED or self.is_training:
            return
        if total_rows - self.rows_at_last_train >= self.batch_rows:
            self.rows_at_last_train = total_rows
            t = threading.Thread(target=self._train_job, daemon=True)
            self._current_thread = t
            t.start()

    def _train_job(self):
        # Reduce OS priority so tracker stays smooth
        try: psutil.Process().nice(10)
        except Exception: pass

        with self._lock:
            self.is_training = True
            self.status = "loading data..."
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            if not os.path.exists(TRACK_LOG_PATH): return
            tracks = load_tracks(TRACK_LOG_PATH)
            if not tracks: return
            X, Y = make_windows(tracks, self.input_len, self.output_len, stride=1)
            if len(X) < 10: return

            all_pts = np.concatenate(tracks, axis=0)
            mean = all_pts.mean(axis=0).astype(np.float32)
            std  = (all_pts.std(axis=0)+1e-6).astype(np.float32)

            Xn = ((X-mean)/std).astype(np.float32)
            Yn = ((Y-mean)/std).astype(np.float32)
            loader = DataLoader(TensorDataset(torch.tensor(Xn), torch.tensor(Yn)),
                                batch_size=64, shuffle=True)

            # Architecture from saved stats
            arch = {"hidden_dim":128,"num_layers":2,"n_heads":4}
            if os.path.exists(self.stats_path):
                with open(self.stats_path) as f:
                    s = json.load(f)
                arch = {k: s.get(k, arch[k]) for k in arch}

            model = TrajectoryLSTM(hidden_dim=arch["hidden_dim"], output_len=self.output_len,
                                    num_layers=arch["num_layers"], n_heads=arch["n_heads"]).to(device)
            if os.path.exists(self.model_path):
                try: model.load_state_dict(torch.load(self.model_path, map_location=device, weights_only=True))
                except Exception: pass

            opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-4)
            wts = torch.linspace(1.0,2.0,self.output_len).to(device)
            wts = wts/wts.sum()

            model.train()
            ep_loss = 0.0
            for ep in range(self.epochs):
                self.status = f"training {ep+1}/{self.epochs}"
                ep_loss = 0.0
                for xb, yb in loader:
                    xb, yb = xb.to(device), yb.to(device)
                    opt.zero_grad()
                    pred = model(xb)
                    loss = (((pred-yb)**2).mean(dim=-1)*wts).sum(dim=-1).mean()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    ep_loss += loss.item()
                    time.sleep(0.005)
                ep_loss /= max(len(loader),1)
                time.sleep(0.02)

            # Save
            self.status = "saving..."
            os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
            torch.save(model.state_dict(), self.model_path)
            with open(self.stats_path,"w") as f:
                json.dump({"mean":mean.tolist(),"std":std.tolist(),
                           "input_len":self.input_len,"output_len":self.output_len,**arch}, f, indent=2)

            # Hot-swap into live predictor
            # If currently running on Kalman (no weights existed at startup),
            # replace it with a freshly loaded LSTMPredictor now.
            live = self.predictor_ref.get("predictor")
            if live and isinstance(live, LSTMPredictor):
                live.model.load_state_dict(torch.load(self.model_path, map_location=live.device, weights_only=True))
                live.model.eval()
                live.norm_stats = {"mean":mean.tolist(),"std":std.tolist()}
                self.status = f"updated ({len(X)} windows)"
                print(f"\n[LSTM] Hot-swap complete — {len(X)} windows, loss={ep_loss:.5f}")
            else:
                # Was on Kalman fallback — upgrade to LSTM now
                new_pred = LSTMPredictor(self.model_path,
                                         input_len=self.input_len,
                                         output_len=self.output_len,
                                         norm_stats={"mean":mean.tolist(),"std":std.tolist()},
                                         hidden_dim=arch["hidden_dim"],
                                         num_layers=arch["num_layers"],
                                         n_heads=arch["n_heads"])
                self.predictor_ref["predictor"] = new_pred
                self.status = f"upgraded to LSTM ({len(X)} windows)"
                print(f"\n[LSTM] Upgraded from Kalman → LSTM — {len(X)} windows, loss={ep_loss:.5f}")
        except Exception as e:
            self.status = f"error: {e}"
            print(f"\n[LSTM trainer ERROR] {e}")
        finally:
            with self._lock:
                self.is_training = False


# ═════════════════════════════════════════════════════════════════════════════
# SNAPSHOT PREDICTOR  (frozen visual dot every HORIZON frames)
# ═════════════════════════════════════════════════════════════════════════════

class SnapshotPredictor:
    """
    Internal : runs predict() every frame on latest history
    External : frozen dot visible for HORIZON frames, then evaluates & renews
    """
    def __init__(self, predictor, horizon):
        self.predictor = predictor
        self.horizon   = horizon
        self.snapshot  = None

    def update(self, frame_count, position_history):
        if self.predictor is None or len(position_history) < 2:
            return None
        history_arr = np.array(position_history, dtype=np.float32)
        current_pos = history_arr[-1]

        # Internal: predict every frame
        latest_future = self.predictor.predict(history_arr, horizon=self.horizon, dt=1.0)
        latest_target = latest_future[-1]

        # Check arrival of frozen snapshot
        if self.snapshot and self.snapshot["active"]:
            self.snapshot["current_frame"] = frame_count
            if frame_count >= self.snapshot["arrive_frame"]:
                err = float(np.linalg.norm(current_pos - np.array(self.snapshot["target"])))
                self.snapshot["error_px"]   = err
                self.snapshot["actual_pos"] = current_pos.tolist()
                self.snapshot["active"]     = False
                return self.snapshot   # return for verdict counting, new snap made next frame

        # Make new snapshot when previous was evaluated
        if self.snapshot is None or not self.snapshot["active"]:
            self.snapshot = {
                "active":       True,
                "origin":       current_pos.tolist(),
                "target":       latest_target.tolist(),
                "made_frame":   frame_count,
                "arrive_frame": frame_count + self.horizon,
                "current_frame":frame_count,
                "error_px":     None,
                "actual_pos":   None,
                "counted":      None,
            }
        return self.snapshot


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
            print("[INFO] LSTM predictor loaded successfully")
            return pred
        except Exception as e:
            print(f"[WARN] Failed to load LSTM ({e}) — falling back to Kalman")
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
    cv2.rectangle(frame,(x,y),(x+w,y+h),color,3)
    cv2.putText(frame,f"{confidence:.2f}",(x+w+5,y+15),cv2.FONT_HERSHEY_SIMPLEX,0.6,color,2)
    if points is not None:
        for p in points:
            px,py = p.ravel()
            cv2.circle(frame,(int(px),int(py)),3,(0,255,0),-1)
    cx,cy = x+w//2,y+h//2
    cv2.circle(frame,(cx,cy),5,color,-1)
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
    target     = tuple(map(int, snapshot["target"]))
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

def main():
    global mouse_click_pos

    cap = cv2.VideoCapture(VIDEO_FILE)
    if not cap.isOpened():
        print(f"ERROR: Cannot open {VIDEO_FILE}"); return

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
    snap_pred     = SnapshotPredictor(predictor, PREDICTION_HORIZON) if predictor else None
    position_history = deque(maxlen=POSITION_HISTORY_LEN)
    track_id      = 0
    total_rows    = 0

    # Accuracy counters
    acc = {"great":0, "good":0, "miss":0, "errors":[], "last_verdict":""}

    # Track log (append mode)
    log_exists = os.path.isfile(TRACK_LOG_PATH) and os.path.getsize(TRACK_LOG_PATH)>0
    log_file   = open(TRACK_LOG_PATH, "a", newline="")
    log_writer = csv.writer(log_file)
    if not log_exists:
        log_writer.writerow(["frame","timestamp","track_id","x","y"])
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
            predictor_ref, LSTM_MODEL_PATH, LSTM_NORM_STATS_PATH,
            ONLINE_INPUT_LEN, ONLINE_OUTPUT_LEN, ONLINE_BATCH_ROWS, ONLINE_EPOCHS, ONLINE_LR)
        print(f"[INFO] Online training ENABLED — every {ONLINE_BATCH_ROWS} rows, {ONLINE_EPOCHS} epochs")

    print(f"[INFO] Predictor: {PREDICTOR_TYPE}, horizon={PREDICTION_HORIZON}f")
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
                    tracked_bbox = bbox
                    pts = tracker.get_points()
                    draw_track(disp, bbox, pts, trail, tracker.get_confidence())

                    tx,ty,tw,th = tracked_bbox
                    center = (tx+tw/2.0, ty+th/2.0)
                    ts     = frame_count/fps
                    position_history.append(center)
                    log_writer.writerow([frame_count, f"{ts:.4f}", track_id,
                                         f"{center[0]:.2f}", f"{center[1]:.2f}"])
                    total_rows += 1
                    if online_trainer:
                        online_trainer.notify_new_row(total_rows)

                    # Keep snap_pred in sync with hot-swapped predictor
                    active_pred = predictor_ref["predictor"]
                    if snap_pred and snap_pred.predictor is not active_pred:
                        snap_pred.predictor = active_pred

                    # Snapshot prediction
                    if ENABLE_FUTURE_PREDICTION and snap_pred:
                        snapshot = snap_pred.update(frame_count, position_history)

                        # Verdict counting (only on arrival frame)
                        if (snapshot and not snapshot["active"]
                                and snapshot["error_px"] is not None
                                and snapshot.get("counted") is None):
                            snapshot["counted"] = True
                            err = snapshot["error_px"]
                            acc["errors"].append(err)
                            if err <= THRESH_GREAT:
                                acc["great"]+=1; acc["last_verdict"]=f"GREAT {err:.0f}px"
                            elif err <= THRESH_GOOD:
                                acc["good"]+=1;  acc["last_verdict"]=f"GOOD  {err:.0f}px"
                            else:
                                acc["miss"]+=1;  acc["last_verdict"]=f"MISS  {err:.0f}px"
                            total_p = acc["great"]+acc["good"]+acc["miss"]
                            on_tgt  = acc["great"]+acc["good"]
                            pct     = 100.0*on_tgt/total_p
                            avg_e   = float(np.mean(acc["errors"]))
                            print(f"[PRED] {acc['last_verdict']:12s} | "
                                  f"G={acc['great']} OK={acc['good']} X={acc['miss']} "
                                  f"({pct:.0f}% on-target) | avg={avg_e:.1f}px")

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
        rows_left = total_rows - online_trainer.rows_at_last_train
        if rows_left > 0 and not online_trainer.is_training:
            print(f"\n[LSTM] End-of-video: training on {rows_left} remaining rows...")
            online_trainer.rows_at_last_train = total_rows
            ft = threading.Thread(target=online_trainer._train_job, daemon=False)
            online_trainer._current_thread = ft; ft.start()
        online_trainer.wait_for_completion(timeout=180.0)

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

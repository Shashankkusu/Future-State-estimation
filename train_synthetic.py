import os
import json
import math
import shutil
import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import TensorDataset, DataLoader

import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from drone_tracker import TrajectoryLSTM, load_tracks, make_windows

def generate_synthetic_data(num_samples=25000, input_len=180, output_len=150):
    total_len = input_len + output_len
    X = []
    Y = []
    
    print("Generating synthetic trajectories (8-shape, square, circle, parabola, random, etc)...")
    for _ in range(num_samples):
        start_x = np.random.uniform(200, 1700)
        start_y = np.random.uniform(200, 800)
        
        t = np.arange(total_len)
        traj_type = np.random.choice(['linear', 'accelerating', 'sine', 'circle', 'hover', 'figure8', 'square', 'parabola', 'random_walk'])
        
        if traj_type == 'hover':
            xs = start_x + np.random.normal(0, 2.0, total_len)
            ys = start_y + np.random.normal(0, 2.0, total_len)
            
        elif traj_type == 'linear':
            vx = np.random.uniform(-40, 40)
            vy = np.random.uniform(-40, 40)
            xs = start_x + vx * t
            ys = start_y + vy * t
            
        elif traj_type == 'accelerating':
            vx = np.random.uniform(-30, 30)
            vy = np.random.uniform(-30, 30)
            ax = np.random.uniform(-0.5, 0.5)
            ay = np.random.uniform(-0.5, 0.5)
            xs = start_x + vx * t + 0.5 * ax * (t ** 2)
            ys = start_y + vy * t + 0.5 * ay * (t ** 2)
            
        elif traj_type == 'sine':
            vx = np.random.uniform(-25, 25)
            vy = np.random.uniform(-25, 25)
            amp = np.random.uniform(50, 300)
            freq = np.random.uniform(0.01, 0.08)
            phase = np.random.uniform(0, 2*np.pi)
            
            norm = math.hypot(vx, vy) + 1e-5
            nx, ny = -vy/norm, vx/norm
            
            xs = start_x + vx * t + nx * amp * np.sin(freq * t + phase)
            ys = start_y + vy * t + ny * amp * np.sin(freq * t + phase)
            
        elif traj_type == 'circle':
            r = np.random.uniform(50, 600)
            angular_vel = np.random.uniform(0.01, 0.15) * np.random.choice([-1, 1])
            angles = angular_vel * t + np.random.uniform(0, 2*np.pi)
            xs = start_x + r * np.cos(angles)
            ys = start_y + r * np.sin(angles)
            
        elif traj_type == 'figure8':
            # Lissajous curve / Figure 8: x = A sin(at+d), y = B sin(bt) where a=1, b=2
            amp_x = np.random.uniform(200, 800)
            amp_y = np.random.uniform(200, 800)
            freq = np.random.uniform(0.01, 0.08)
            phase = np.random.uniform(0, 2*np.pi)
            xs = start_x + amp_x * np.sin(freq * t + phase)
            ys = start_y + amp_y * np.sin(2 * freq * t + phase)
            
        elif traj_type == 'square':
            # Moving in a square. We simulate this by defining corners and interpolating
            side = np.random.uniform(200, 800)
            speed = np.random.uniform(10, 40)
            # Create a path of length 4*side
            path_len = 4 * side
            dists = (t * speed) % path_len
            xs = np.zeros(total_len)
            ys = np.zeros(total_len)
            for i, d in enumerate(dists):
                if d < side:
                    xs[i], ys[i] = d, 0
                elif d < 2*side:
                    xs[i], ys[i] = side, d - side
                elif d < 3*side:
                    xs[i], ys[i] = side - (d - 2*side), side
                else:
                    xs[i], ys[i] = 0, side - (d - 3*side)
            # randomly rotate the square
            theta = np.random.uniform(0, 2*np.pi)
            xr = xs * np.cos(theta) - ys * np.sin(theta)
            yr = xs * np.sin(theta) + ys * np.cos(theta)
            xs, ys = start_x + xr, start_y + yr
            
        elif traj_type == 'parabola':
            # y = a*x^2 + bx + c, mapped to time
            vx = np.random.uniform(-30, 30)
            vy = np.random.uniform(-40, 40)
            ax = 0 # usually gravity is in Y
            ay = np.random.uniform(0.1, 0.5) * np.random.choice([-1, 1])
            xs = start_x + vx * t
            ys = start_y + vy * t + 0.5 * ay * (t ** 2)
            # Random rotation
            theta = np.random.uniform(0, 2*np.pi)
            xr = (xs - start_x) * np.cos(theta) - (ys - start_y) * np.sin(theta)
            yr = (xs - start_x) * np.sin(theta) + (ys - start_y) * np.cos(theta)
            xs, ys = start_x + xr, start_y + yr

        elif traj_type == 'random_walk':
            # Accumulate random velocity changes
            vx = np.random.normal(0, 1, total_len).cumsum() * 0.1
            vy = np.random.normal(0, 1, total_len).cumsum() * 0.1
            xs = start_x + vx.cumsum()
            ys = start_y + vy.cumsum()
        
        # Add optical flow tracking jitter
        xs += np.random.normal(0, 1.0, total_len)
        ys += np.random.normal(0, 1.0, total_len)
        
        traj = np.stack([xs, ys], axis=-1)
        X.append(traj[:input_len])
        Y.append(traj[input_len:])
        
    return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32)

def train_synthetic():
    _HERE = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(_HERE, "models", "lstm_predictor.pt")
    stats_path = os.path.join(_HERE, "models", "norm_stats.json")
    backup_path = os.path.join(_HERE, "models", "lstm_predictor_backup.pt")
    track_log_path = os.path.join(_HERE, "track_log.csv")
    
    if os.path.exists(stats_path):
        with open(stats_path, "r") as f:
            stats = json.load(f)
    else:
        # Generate initial stats and save
        mean = [0.0, 0.0]
        std = [500.0, 500.0]  # reasonable default scale for both x and y
        stats = {
            "mean": mean,
            "std": std,
            "input_len": 180,
            "output_len": 60,
            "hidden_dim": 128,
            "num_layers": 2,
            "n_heads": 4
        }
        with open(stats_path, "w") as f:
            json.dump(stats, f)
            
    mean = np.array(stats["mean"], dtype=np.float32)
    std = np.array(stats["std"], dtype=np.float32)
    input_len = stats.get("input_len", 180)
    output_len = stats.get("output_len", 150)
    hidden_dim = stats.get("hidden_dim", 128)
    num_layers = stats.get("num_layers", 2)
    n_heads = stats.get("n_heads", 4)
    
    X_syn, Y_syn = generate_synthetic_data(num_samples=25000, input_len=input_len, output_len=output_len)
    
    X_real, Y_real = [], []
    if os.path.exists(track_log_path):
        print(f"Loading real tracks from {track_log_path}...")
        try:
            tracks = load_tracks(track_log_path)
            Xr, Yr = make_windows(tracks, input_len=input_len, output_len=output_len, stride=5)
            # Filter NaNs
            valid_mask = ~np.isnan(Xr).any(axis=(1,2)) & ~np.isnan(Yr).any(axis=(1,2))
            Xr = Xr[valid_mask]
            Yr = Yr[valid_mask]
            if len(Xr) > 0:
                print(f"Loaded {len(Xr)} real windows from track_log!")
                # Duplicate the real data so it has a stronger presence in the dataset
                repeats = max(1, 5000 // len(Xr))
                X_real = np.tile(Xr, (repeats, 1, 1))
                Y_real = np.tile(Yr, (repeats, 1, 1))
                print(f"Duplicated real data to {len(X_real)} examples to ensure strong learning.")
        except Exception as e:
            print(f"Could not load track_log.csv: {e}")
            
    if len(X_real) > 0:
        X_all = np.concatenate([X_syn, X_real], axis=0)
        Y_all = np.concatenate([Y_syn, Y_real], axis=0)
    else:
        X_all, Y_all = X_syn, Y_syn

    print(f"Total training examples: {len(X_all)}")
    
    origin = X_all[:, -1:, :]
    Xn = (X_all - origin) / (std + 1e-8)
    Yn = (Y_all - origin) / (std + 1e-8)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    tensor_x = torch.tensor(Xn)
    tensor_y = torch.tensor(Yn)
    
    split_idx = int(0.9 * len(tensor_x))
    train_ds = TensorDataset(tensor_x[:split_idx], tensor_y[:split_idx])
    val_ds = TensorDataset(tensor_x[split_idx:], tensor_y[split_idx:])
    
    train_loader = DataLoader(train_ds, batch_size=512, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)
    
    model = TrajectoryLSTM(
        input_dim=2, 
        hidden_dim=hidden_dim, 
        output_len=output_len, 
        num_layers=num_layers, 
        n_heads=n_heads, 
        dropout=0.4
    ).to(device)
    
    if os.path.exists(model_path):
        print(f"Loading existing weights from {model_path}...")
        try:
            model.load_state_dict(torch.load(model_path, map_location=device))
            shutil.copy(model_path, backup_path)
        except Exception as e:
            print(f"Architecture mismatch. Starting fresh.")
    
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    
    time_w = torch.linspace(0.75, 1.25, output_len, device=device)
    time_w = time_w / time_w.mean()
    
    epochs = 15
    best_val_loss = float('inf')
    
    print(f"\nStarting fine-tuning on {device}...")
    for ep in range(epochs):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            
            pred = model(xb)
            frame_loss = F.smooth_l1_loss(pred, yb, reduction='none').mean(dim=-1)
            loss = (frame_loss * time_w).mean()
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            
            train_loss += loss.item()
            
        train_loss /= len(train_loader)
        
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb)
                frame_loss = F.smooth_l1_loss(pred, yb, reduction='none').mean(dim=-1)
                loss = (frame_loss * time_w).mean()
                val_loss += loss.item()
        val_loss /= len(val_loader)
        
        scheduler.step(val_loss)
        print(f"Epoch {ep+1:02d}/{epochs} | Train Loss: {train_loss:.5f} | Val Loss: {val_loss:.5f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), model_path)

    print(f"\nTraining complete! Best Val Loss: {best_val_loss:.5f}")
    print(f"Model saved and overwritten into: {model_path}")

if __name__ == "__main__":
    train_synthetic()

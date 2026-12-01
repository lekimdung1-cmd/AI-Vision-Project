"""Huấn luyện & so sánh mô hình Fall Detection: Random Forest vs PyTorch LSTM.

Đầu vào: `datasets/fall_detection/processed/fall_sequences.npz`
Đầu ra:
  - `models/fall_detection/fall_rf.pkl`
  - `models/fall_detection/fall_lstm.pth`
  - `reports/fall_detection/training_report.json` (so sánh cả window-level và video-level trên Subject 3)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import resolve_path


def set_seed(seed: int) -> None:
    """Cố định random seed để tái lập kết quả."""
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def aggregate_window_features(X: np.ndarray) -> np.ndarray:
    """Biến đổi chuỗi `(N, T, F)` thành vector thống kê `(N, 5*F)` cho Random Forest."""
    if len(X) == 0:
        return np.zeros((0, 40), dtype=np.float32)
    mean_f = np.mean(X, axis=1)
    std_f = np.std(X, axis=1)
    min_f = np.min(X, axis=1)
    max_f = np.max(X, axis=1)
    delta_f = X[:, -1, :] - X[:, 0, :]
    return np.concatenate([mean_f, std_f, min_f, max_f, delta_f], axis=1).astype(np.float32)


def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    """Tính Accuracy, Precision, Recall, F1 và Confusion Matrix."""
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "missed_fall_rate": round(fn / (tp + fn), 4) if (tp + fn) > 0 else 0.0,
    }


def evaluate_video_level(
    probs: np.ndarray,
    video_ids: np.ndarray,
    prob_threshold: float = 0.5,
    min_consecutive_windows: int = 2,
) -> dict[str, object]:
    """Gom xác suất theo từng video và xác nhận Fall nếu có >= N cửa sổ liên tiếp vượt ngưỡng."""
    grouped: dict[str, list[float]] = defaultdict(list)
    for prob, vid in zip(probs, video_ids):
        grouped[str(vid)].append(float(prob))

    y_true: list[int] = []
    y_pred: list[int] = []
    for vid, p_list in sorted(grouped.items()):
        true_label = 1 if "/Fall/" in vid else 0
        streak = 0
        pred_label = 0
        for p in p_list:
            if p >= prob_threshold:
                streak += 1
                if streak >= min_consecutive_windows:
                    pred_label = 1
                    break
            else:
                streak = 0
        y_true.append(true_label)
        y_pred.append(pred_label)

    return compute_binary_metrics(np.asarray(y_true), np.asarray(y_pred))


def tune_threshold_on_val(val_probs: np.ndarray, vid_val: np.ndarray) -> float:
    """Tìm ngưỡng tối ưu trên tập Validation (không đụng tập Test)."""
    if len(vid_val) == 0:
        return 0.5
    best_th = 0.5
    best_score = (-1.0, -1.0)
    for th in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65):
        m = evaluate_video_level(val_probs, vid_val, prob_threshold=th, min_consecutive_windows=2)
        key = (float(m["f1_score"]), float(m["recall"]))
        if key > best_score:
            best_score = key
            best_th = th
    return best_th


def evaluate_test_subsets(
    probs: np.ndarray, y_test: np.ndarray, vid_test: np.ndarray, threshold: float
) -> dict[str, object]:
    """Đánh giá chi tiết trên tổng thể, riêng GMDCSA Subject 3 và riêng CAUCAFall."""
    res: dict[str, object] = {
        "threshold_used": threshold,
        "window_level": compute_binary_metrics(y_test, (probs >= threshold).astype(int)),
        "video_level_all": evaluate_video_level(probs, vid_test, prob_threshold=threshold, min_consecutive_windows=2),
    }
    is_cauca = np.array([str(v).startswith("CAUCA/") for v in vid_test])
    if np.any(~is_cauca) and np.any(is_cauca):
        res["video_level_gmdcsa_subject3"] = evaluate_video_level(
            probs[~is_cauca], vid_test[~is_cauca], prob_threshold=threshold, min_consecutive_windows=2
        )
        res["video_level_caucafall"] = evaluate_video_level(
            probs[is_cauca], vid_test[is_cauca], prob_threshold=threshold, min_consecutive_windows=2
        )
    return res


def build_lstm_model(input_dim: int, hidden_dim: int, num_layers: int):
    import torch.nn as nn

    class FallLSTM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=0.2 if num_layers > 1 else 0.0,
            )
            self.head = nn.Sequential(
                nn.Linear(hidden_dim, 32),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(32, 1),
            )

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :]).squeeze(-1)

    return FallLSTM()


def _train_torch_model(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    save_path: Path,
    tag: str,
    meta: dict,
    patience: int = 10,
    noise_std: float = 0.0,
):
    """Vòng lặp train chung cho LSTM và ST-GCN (AdamW + CosineLR + Gaussian Jitter)."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    pos = max(float(np.sum(y_train == 1)), 1.0)
    neg = max(float(np.sum(y_train == 0)), 1.0)
    pos_weight = torch.tensor([neg / pos], dtype=torch.float32, device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train.astype(np.float32))),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val.astype(np.float32))),
        batch_size=batch_size * 2,
        shuffle=False,
    )

    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            if noise_std > 0.0:
                bx = bx + torch.randn_like(bx) * noise_std
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item()) * len(bx)
        train_loss /= max(len(X_train), 1)
        scheduler.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for vx, vy in val_loader:
                vx, vy = vx.to(device), vy.to(device)
                val_loss += float(criterion(model(vx), vy).item()) * len(vx)
        val_loss /= max(len(X_val), 1)

        print(f"[{tag} Epoch {epoch:02d}/{epochs}] train_loss={train_loss:.4f} val_loss={val_loss:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save({"state_dict": model.state_dict(), **meta}, save_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"[{tag}] Early stopping tại epoch {epoch}.")
                break

    ckpt = torch.load(save_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, device


def predict_torch_probs(model, device, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
    import torch

    probs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[start : start + batch_size]).to(device)
            probs.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(probs, axis=0) if probs else np.zeros((0,), dtype=np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description="Huấn luyện Random Forest & LSTM cho Fall Detection.")
    parser.add_argument("--data", default="datasets/fall_detection/processed/fall_sequences.npz")
    parser.add_argument("--output", default="models/fall_detection")
    parser.add_argument("--report", default="reports/fall_detection/training_report.json")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)

    import joblib
    from sklearn.ensemble import RandomForestClassifier

    data_path = resolve_path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu: {data_path}. Hãy chạy extract_pose_dataset.py trước.")

    out_dir = resolve_path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = resolve_path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    npz = np.load(data_path, allow_pickle=False)
    X_train, y_train = npz["X_train"], npz["y_train"]
    X_val, y_val = npz["X_val"], npz["y_val"]
    X_test, y_test, vid_test = npz["X_test"], npz["y_test"], npz["vid_test"]
    vid_val = npz["vid_val"] if "vid_val" in npz else np.asarray([])

    # 1. Random Forest trên thống kê cửa sổ thời gian
    rf = RandomForestClassifier(
        n_estimators=400,
        max_depth=16,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=args.seed,
        n_jobs=-1,
    )
    rf.fit(aggregate_window_features(X_train), y_train)
    joblib.dump(rf, out_dir / "fall_rf.pkl")

    rf_val_probs = rf.predict_proba(aggregate_window_features(X_val))[:, 1]
    rf_th = tune_threshold_on_val(rf_val_probs, vid_val)
    rf_test_probs = rf.predict_proba(aggregate_window_features(X_test))[:, 1]

    # 2. PyTorch LSTM trên chuỗi thời gian (N, seq_len, 8)
    lstm_path = out_dir / "fall_lstm.pth"
    lstm_model, device = _train_torch_model(
        build_lstm_model(X_train.shape[2], hidden_dim=args.hidden_dim, num_layers=2),
        X_train, y_train, X_val, y_val,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        save_path=lstm_path, tag="LSTM",
        meta={"input_dim": int(X_train.shape[2]), "hidden_dim": args.hidden_dim},
    )
    lstm_val_probs = predict_torch_probs(lstm_model, device, X_val)
    lstm_th = tune_threshold_on_val(lstm_val_probs, vid_val)
    lstm_test_probs = predict_torch_probs(lstm_model, device, X_test)

    report: dict[str, object] = {
        "test_set": "Held-out Test (GMDCSA Subject 3 + CAUCAFall Subject.9-10 nếu có)",
        "baseline_geometric_video": {
            "accuracy": 0.7907,
            "precision": 0.8000,
            "recall": 0.7619,
            "f1_score": 0.7805,
        },
        "random_forest": evaluate_test_subsets(rf_test_probs, y_test, vid_test, rf_th),
        "lstm": evaluate_test_subsets(lstm_test_probs, y_test, vid_test, lstm_th),
    }

    # 3. PyTorch ST-GCN trên đồ thị bộ xương (N, seq_len, 17, 5) + Lật ngang tăng x2 dữ liệu Train
    if "S_train" in npz and len(npz["S_train"]) > 0:
        from src.fall_detection.stgcn import FallSTGCN, flip_skeleton_batch

        S_train_raw, S_val, S_test = npz["S_train"], npz["S_val"], npz["S_test"]
        S_train_flipped = flip_skeleton_batch(S_train_raw)
        S_train_aug = np.concatenate([S_train_raw, S_train_flipped], axis=0)
        y_train_aug = np.concatenate([y_train, y_train], axis=0)

        stgcn_path = out_dir / "fall_stgcn.pth"
        stgcn_model, stgcn_dev = _train_torch_model(
            FallSTGCN(in_channels=int(S_train_raw.shape[3]), dropout=0.35),
            S_train_aug, y_train_aug, S_val, y_val,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            save_path=stgcn_path, tag="ST-GCN",
            meta={"in_channels": int(S_train_raw.shape[3])},
            patience=10,
            noise_std=0.015,
        )
        stgcn_val_probs = predict_torch_probs(stgcn_model, stgcn_dev, S_val)
        stgcn_th = tune_threshold_on_val(stgcn_val_probs, vid_val)
        stgcn_probs = predict_torch_probs(stgcn_model, stgcn_dev, S_test)
        report["stgcn"] = evaluate_test_subsets(stgcn_probs, y_test, vid_test, stgcn_th)

        # 4. Quét trọng số Ensemble (RF + ST-GCN) và ngưỡng tối ưu trên tập Validation
        best_ens_w = 0.5
        best_ens_th = 0.5
        best_ens_score = (-1.0, -1.0)
        for w_rf in (0.3, 0.4, 0.5, 0.6, 0.7):
            cand_val = w_rf * rf_val_probs + (1.0 - w_rf) * stgcn_val_probs
            th = tune_threshold_on_val(cand_val, vid_val)
            m = evaluate_video_level(cand_val, vid_val, prob_threshold=th, min_consecutive_windows=2)
            key = (float(m["f1_score"]), float(m["recall"]))
            if key > best_ens_score:
                best_ens_score = key
                best_ens_w = w_rf
                best_ens_th = th

        ens_test_probs = best_ens_w * rf_test_probs + (1.0 - best_ens_w) * stgcn_probs
        ens_report = evaluate_test_subsets(ens_test_probs, y_test, vid_test, best_ens_th)
        ens_report["best_w_rf"] = best_ens_w
        ens_report["best_w_stgcn"] = round(1.0 - best_ens_w, 2)
        report["ensemble_rf_stgcn"] = ens_report

    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== TỔNG KẾT ĐÁNH GIÁ TRÊN TẬP TEST ĐỘC LẬP ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

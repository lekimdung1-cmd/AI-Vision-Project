"""Huấn luyện và đánh giá bộ phân loại Hand Gesture (Random Forest vs MLP).

Đầu vào: `datasets/hand_gesture/processed/{train,val,test}.csv` (do `prepare_dataset.py` tạo).
Đầu ra:
  - Model tốt nhất + `label_encoder.pkl` + `feature_scaler.pkl` trong `models/hand_gesture/`
  - Báo cáo đánh giá `reports/hand_gesture/evaluation_report.json`
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import load_config, resolve_path


def load_processed_split(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Đọc file CSV đã trích xuất 78 features thành `(X, y)`."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu split: {csv_path}")

    features: list[list[float]] = []
    labels: list[str] = []
    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header is None:
            raise ValueError(f"File CSV rỗng: {csv_path}")
        for row in reader:
            if not row:
                continue
            labels.append(row[2])
            features.append([float(v) for v in row[3:]])

    if not features:
        raise ValueError(f"Không có mẫu dữ liệu nào trong: {csv_path}")
    return np.asarray(features, dtype=np.float32), np.asarray(labels)


def evaluate_model(model: object, X: np.ndarray, y_true: np.ndarray, class_names: list[str]) -> dict[str, object]:
    """Tính Accuracy, Precision, Recall, Macro F1 và Confusion Matrix."""
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

    y_pred = model.predict(X)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
        ),
    }


def train_and_compare(config_path: str | Path, data_dir: str | Path, model_dir: str | Path, report_dir: str | Path) -> dict[str, object]:
    """Huấn luyện Random Forest và MLP, so sánh trên validation và đánh giá 1 lần trên test."""
    try:
        import joblib
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.neural_network import MLPClassifier
        from sklearn.preprocessing import LabelEncoder, StandardScaler
    except ImportError as exc:
        raise ImportError(
            f"Thiếu thư viện ML ({exc}). Hãy cài đặt 'scikit-learn' và 'joblib' trên môi trường chạy."
        ) from exc

    cfg = load_config(config_path)
    clf_cfg = cfg.get("classifier", {})
    rf_cfg = clf_cfg.get("random_forest", {})
    mlp_cfg = clf_cfg.get("mlp", {})

    data_path = resolve_path(data_dir)
    out_model_dir = resolve_path(model_dir)
    out_report_dir = resolve_path(report_dir)
    out_model_dir.mkdir(parents=True, exist_ok=True)
    out_report_dir.mkdir(parents=True, exist_ok=True)

    X_train, y_train_raw = load_processed_split(data_path / "train.csv")
    val_csv = data_path / "val.csv"
    test_csv = data_path / "test.csv"

    encoder = LabelEncoder()
    y_train = encoder.fit_transform(y_train_raw)
    class_names = [str(c) for c in encoder.classes_]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    rf = RandomForestClassifier(
        n_estimators=int(rf_cfg.get("n_estimators", 100)),
        max_depth=rf_cfg.get("max_depth", 15),
        min_samples_split=int(rf_cfg.get("min_samples_split", 5)),
        min_samples_leaf=int(rf_cfg.get("min_samples_leaf", 2)),
        random_state=int(rf_cfg.get("random_state", 42)),
        n_jobs=int(rf_cfg.get("n_jobs", -1)),
    )
    rf.fit(X_train, y_train)

    mlp = MLPClassifier(
        hidden_layer_sizes=tuple(mlp_cfg.get("hidden_layer_sizes", [256, 128, 64])),
        activation=str(mlp_cfg.get("activation", "relu")),
        solver=str(mlp_cfg.get("solver", "adam")),
        max_iter=int(mlp_cfg.get("max_iter", 500)),
        random_state=int(mlp_cfg.get("random_state", 42)),
        early_stopping=bool(mlp_cfg.get("early_stopping", True)),
        validation_fraction=float(mlp_cfg.get("validation_fraction", 0.1)),
    )
    mlp.fit(X_train_scaled, y_train)

    report: dict[str, object] = {"classes": class_names, "models": {}}

    # Chọn model dựa trên validation (nếu có val.csv), tuyệt đối không dùng test để chọn model
    if val_csv.exists():
        X_val, y_val_raw = load_processed_split(val_csv)
        y_val = encoder.transform(y_val_raw)
        rf_val = evaluate_model(rf, X_val, y_val, class_names)
        mlp_val = evaluate_model(mlp, scaler.transform(X_val), y_val, class_names)
        best_name = "mlp" if mlp_val["macro_f1"] > rf_val["macro_f1"] else "random_forest"
        report["validation"] = {"random_forest": rf_val, "mlp": mlp_val, "selected_model": best_name}
    else:
        best_name = "random_forest"
        report["validation"] = {"note": "Không có val.csv, mặc định chọn random_forest."}

    if test_csv.exists():
        X_test, y_test_raw = load_processed_split(test_csv)
        y_test = encoder.transform(y_test_raw)
        report["test"] = {
            "random_forest": evaluate_model(rf, X_test, y_test, class_names),
            "mlp": evaluate_model(mlp, scaler.transform(X_test), y_test, class_names),
        }

    joblib.dump(rf, out_model_dir / "gesture_rf.pkl")
    joblib.dump(mlp, out_model_dir / "gesture_mlp.pkl")
    joblib.dump(encoder, out_model_dir / "label_encoder.pkl")
    joblib.dump(scaler, out_model_dir / "feature_scaler.pkl")
    report["best_model"] = best_name

    report_path = out_report_dir / "evaluation_report.json"
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Huấn luyện và so sánh Random Forest vs MLP cho Hand Gesture.")
    parser.add_argument("--config", default="configs/gesture_config.yaml", help="Đường dẫn file config.")
    parser.add_argument("--data", default="datasets/hand_gesture/processed", help="Thư mục dữ liệu processed.")
    parser.add_argument("--output", default="models/hand_gesture", help="Thư mục lưu model.")
    parser.add_argument("--report", default="reports/hand_gesture", help="Thư mục lưu báo cáo đánh giá.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = train_and_compare(args.config, args.data, args.output, args.report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

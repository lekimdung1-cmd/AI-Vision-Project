"""Tạo vùng cắt (ROI) quanh cổ tay từ YOLO Pose để nhận diện bàn tay ở xa trên frame độ phân giải cao."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_ELBOW, RIGHT_ELBOW = 7, 8
LEFT_WRIST, RIGHT_WRIST = 9, 10

_ARMS: tuple[tuple[int, int, int], ...] = (
    (LEFT_WRIST, LEFT_ELBOW, LEFT_SHOULDER),
    (RIGHT_WRIST, RIGHT_ELBOW, RIGHT_SHOULDER),
)


@dataclass
class HandROI:
    """Vùng cắt vuông trên frame gốc, kèm vị trí cổ tay ước lượng để gán bàn tay -> (người, tay)."""

    box: tuple[int, int, int, int]
    anchors: dict[int, tuple[float, float]] = field(default_factory=dict)
    hand_len_px: float = 0.0


def _square_box(cx: float, cy: float, side: float, frame_w: int, frame_h: int) -> tuple[int, int, int, int] | None:
    half = 0.5 * side
    x1, y1 = int(round(cx - half)), int(round(cy - half))
    x2, y2 = int(round(cx + half)), int(round(cy + half))
    # Dịch box vào trong khung hình thay vì cắt méo
    if x1 < 0:
        x2, x1 = x2 - x1, 0
    if y1 < 0:
        y2, y1 = y2 - y1, 0
    if x2 > frame_w:
        x1, x2 = max(0, x1 - (x2 - frame_w)), frame_w
    if y2 > frame_h:
        y1, y2 = max(0, y1 - (y2 - frame_h)), frame_h
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return x1, y1, x2, y2


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / float(area_a + area_b - inter)


def compute_hand_rois(
    keypoints: np.ndarray,
    bbox: list[float] | np.ndarray,
    raw_shape: tuple[int, int],
    scale_xy: tuple[float, float] = (1.0, 1.0),
    roi_scale: float = 0.45,
    min_side: int = 96,
    min_keypoint_confidence: float = 0.2,
    merge_iou: float = 0.3,
) -> list[HandROI]:
    """Tính ROI quanh 2 cổ tay của 1 người.

    Args:
        keypoints: (17, 3) COCO keypoints trên frame xử lý (đã resize).
        bbox: [x1, y1, x2, y2] trên frame xử lý.
        raw_shape: (H, W) của frame gốc độ phân giải cao.
        scale_xy: hệ số (sx, sy) đổi toạ độ frame xử lý -> frame gốc.
    """
    raw_h, raw_w = int(raw_shape[0]), int(raw_shape[1])
    sx, sy = float(scale_xy[0]), float(scale_xy[1])
    kp = np.asarray(keypoints, dtype=np.float32).copy()
    kp[:, 0] *= sx
    kp[:, 1] *= sy
    bw = max(1.0, (float(bbox[2]) - float(bbox[0])) * sx)
    bh = max(1.0, (float(bbox[3]) - float(bbox[1])) * sy)
    body_len = max(bw, bh)
    hand_len = 0.11 * body_len
    base_side = max(float(min_side), roi_scale * body_len)

    rois: list[HandROI] = []
    for wrist_i, elbow_i, shoulder_i in _ARMS:
        wrist_ok = kp[wrist_i, 2] >= min_keypoint_confidence
        elbow_ok = kp[elbow_i, 2] >= min_keypoint_confidence
        shoulder_ok = kp[shoulder_i, 2] >= min_keypoint_confidence
        side = base_side
        if wrist_ok:
            wx, wy = float(kp[wrist_i, 0]), float(kp[wrist_i, 1])
            cx, cy = wx, wy
            if elbow_ok:
                d = np.array([wx - kp[elbow_i, 0], wy - kp[elbow_i, 1]], dtype=np.float32)
                n = float(np.linalg.norm(d))
                if n > 1e-3:
                    # Bàn tay nằm tiếp nối cẳng tay -> dời tâm ROI về phía các ngón
                    cx += 0.5 * hand_len * float(d[0]) / n
                    cy += 0.5 * hand_len * float(d[1]) / n
        elif elbow_ok and shoulder_ok:
            ex, ey = float(kp[elbow_i, 0]), float(kp[elbow_i, 1])
            wx = ex + (ex - float(kp[shoulder_i, 0]))
            wy = ey + (ey - float(kp[shoulder_i, 1]))
            cx, cy = wx, wy
            side = 1.4 * base_side
        else:
            continue

        box = _square_box(cx, cy, side, raw_w, raw_h)
        if box is None:
            continue
        rois.append(HandROI(box=box, anchors={wrist_i: (wx, wy)}, hand_len_px=hand_len))

    # 2 tay sát nhau (chắp tay, khoanh tay) -> gộp thành 1 ROI để không chạy MediaPipe 2 lần
    if len(rois) == 2 and _iou(rois[0].box, rois[1].box) >= merge_iou:
        a, b = rois
        x1, y1 = min(a.box[0], b.box[0]), min(a.box[1], b.box[1])
        x2, y2 = max(a.box[2], b.box[2]), max(a.box[3], b.box[3])
        merged = _square_box(0.5 * (x1 + x2), 0.5 * (y1 + y2), max(x2 - x1, y2 - y1), raw_w, raw_h)
        if merged is not None:
            rois = [HandROI(box=merged, anchors={**a.anchors, **b.anchors}, hand_len_px=hand_len)]
    return rois


def map_roi_landmarks(
    landmarks: np.ndarray, box: tuple[int, int, int, int], raw_shape: tuple[int, int]
) -> np.ndarray:
    """Đổi landmarks chuẩn hoá theo ROI -> chuẩn hoá theo toàn frame (cùng hệ toạ độ lúc train)."""
    raw_h, raw_w = float(raw_shape[0]), float(raw_shape[1])
    x1, y1, x2, y2 = box
    cw, ch = float(x2 - x1), float(y2 - y1)
    out = np.asarray(landmarks, dtype=np.float32).copy()
    out[:, 0] = (x1 + out[:, 0] * cw) / raw_w
    out[:, 1] = (y1 + out[:, 1] * ch) / raw_h
    if out.shape[1] > 2:
        out[:, 2] = out[:, 2] * (cw / raw_w)
    return out


@dataclass
class AssignedHand:
    """Bàn tay đã gán về (người, cổ tay) để làm mượt và giữ cử chỉ khẩn cấp ổn định theo thời gian."""

    key: int
    person_id: int
    detection: object


def _assign_full_frame_dets(
    dets: list[object], proc_shape: tuple[int, int], persons: list[object]
) -> list[AssignedHand]:
    proc_h, proc_w = float(proc_shape[0]), float(proc_shape[1])
    out: list[AssignedHand] = []
    for idx, det in enumerate(dets):
        if persons:
            wx = float(det.landmarks[0, 0]) * proc_w
            wy = float(det.landmarks[0, 1]) * proc_h
            best_pid = int(persons[0].track_id)
            best_side = LEFT_WRIST
            best_d2 = float("inf")
            for p in persons:
                kp = p.keypoints
                cx = 0.5 * (float(p.bbox[0]) + float(p.bbox[2]))
                cy = 0.5 * (float(p.bbox[1]) + float(p.bbox[3]))
                for side in (LEFT_WRIST, RIGHT_WRIST):
                    ax = float(kp[side, 0]) if kp[side, 2] >= 0.2 else cx
                    ay = float(kp[side, 1]) if kp[side, 2] >= 0.2 else cy
                    d2 = (ax - wx) ** 2 + (ay - wy) ** 2
                    if d2 < best_d2:
                        best_d2 = d2
                        best_pid = int(p.track_id)
                        best_side = side
            out.append(AssignedHand(key=best_pid * 100 + best_side, person_id=best_pid, detection=det))
        else:
            out.append(AssignedHand(key=-(idx + 1), person_id=idx, detection=det))
    return out


def detect_hands_with_rois(
    landmarker: object,
    raw_frame: np.ndarray,
    proc_shape: tuple[int, int],
    persons: list[object],
    roi_cfg: dict | None,
    fallback_frame: np.ndarray | None = None,
) -> list[AssignedHand]:
    """Dò toàn frame trước cho bàn tay gần (không cắt cụt ngón, nhanh); nếu không thấy mới cắt ROI cổ tay trên frame gốc cho bàn tay xa 3-6m."""
    raw_h, raw_w = raw_frame.shape[:2]
    cfg = roi_cfg or {}

    # Ưu tiên dò toàn frame trước khi có fallback_frame (tầm gần/trung: 1 lần gọi, không cắt cụt ngón)
    if roi_cfg is None:
        fb = fallback_frame if fallback_frame is not None else raw_frame
        return _assign_full_frame_dets(landmarker.detect(fb), proc_shape, persons)

    use_full_first = bool(cfg.get("fallback_full_frame", True)) and fallback_frame is not None
    if use_full_first:
        full_dets = landmarker.detect(fallback_frame)
        if full_dets:
            return _assign_full_frame_dets(full_dets, proc_shape, persons)

    if persons:
        sx = raw_w / float(proc_shape[1])
        sy = raw_h / float(proc_shape[0])
        max_persons = int(cfg.get("max_persons", 4))
        ranked = sorted(
            persons,
            key=lambda p: (p.bbox[2] - p.bbox[0]) * (p.bbox[3] - p.bbox[1]),
            reverse=True,
        )[:max_persons]

        candidates: list[tuple[float, int, int, object, float, float, float]] = []
        for person in ranked:
            rois = compute_hand_rois(
                person.keypoints,
                person.bbox,
                (raw_h, raw_w),
                scale_xy=(sx, sy),
                roi_scale=float(cfg.get("roi_scale", 0.45)),
                min_side=int(cfg.get("min_side", 96)),
                min_keypoint_confidence=float(cfg.get("min_keypoint_confidence", 0.2)),
            )
            for roi in rois:
                for det in landmarker.detect_in_roi(raw_frame, roi.box):
                    wx = float(det.landmarks[0, 0]) * raw_w
                    wy = float(det.landmarks[0, 1]) * raw_h
                    side = min(
                        roi.anchors,
                        key=lambda k: (roi.anchors[k][0] - wx) ** 2 + (roi.anchors[k][1] - wy) ** 2,
                    )
                    key = int(person.track_id) * 100 + int(side)
                    candidates.append(
                        (float(det.score), key, int(person.track_id), det, wx, wy, roi.hand_len_px)
                    )

        # Loại trùng: cùng (người, cổ tay) hoặc 2 phát hiện chồng lên cùng 1 bàn tay ở 2 ROI giao nhau
        candidates.sort(key=lambda c: c[0], reverse=True)
        kept: list[tuple[float, int, int, object, float, float, float]] = []
        for cand in candidates:
            _, key, _, _, wx, wy, hand_len = cand
            dup = any(
                k[1] == key or ((k[4] - wx) ** 2 + (k[5] - wy) ** 2) < (0.6 * max(hand_len, k[6])) ** 2
                for k in kept
            )
            if not dup:
                kept.append(cand)
        results = [AssignedHand(key=c[1], person_id=c[2], detection=c[3]) for c in kept]
        if results:
            return results

    if bool(cfg.get("fallback_full_frame", True)) and not use_full_first:
        return _assign_full_frame_dets(landmarker.detect(raw_frame), proc_shape, persons)
    return []

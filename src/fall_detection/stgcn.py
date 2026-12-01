"""Spatial-Temporal Graph Convolutional Network (ST-GCN) cho nhận diện té ngã trên 17 COCO keypoints.

Cài đặt sạch bằng PyTorch thuần (học hỏi kiến trúc đồ thị không-thời gian ST-GCN,
không sao chép mã nguồn từ repo không rõ giấy phép).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


NUM_JOINTS = 17

# Kết nối xương chuẩn COCO-17 (giống COCO_SKELETON)
COCO_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)


def build_coco_adjacency() -> np.ndarray:
    """Tạo ma trận kề chuẩn hóa gồm 3 phân vùng không gian `(3, 17, 17)`.

    3 phân vùng:
      0: Self-connections (đơn vị)
      1: Hướng tâm về hông/vai (inward)
      2: Hướng ra các chi (outward)
    """
    adj_self = np.eye(NUM_JOINTS, dtype=np.float32)
    adj_in = np.zeros((NUM_JOINTS, NUM_JOINTS), dtype=np.float32)
    adj_out = np.zeros((NUM_JOINTS, NUM_JOINTS), dtype=np.float32)

    # Khoảng cách topo từ trung tâm hông (11, 12) để phân hướng inward / outward
    center_dist = [3, 4, 4, 5, 5, 1, 1, 2, 2, 3, 3, 0, 0, 1, 1, 2, 2]
    for i, j in COCO_EDGES:
        if center_dist[i] >= center_dist[j]:
            adj_in[j, i] = 1.0
            adj_out[i, j] = 1.0
        else:
            adj_in[i, j] = 1.0
            adj_out[j, i] = 1.0

    def _row_norm(mat: np.ndarray) -> np.ndarray:
        deg = np.sum(mat, axis=1, keepdims=True)
        deg = np.where(deg > 0, deg, 1.0)
        return mat / deg

    return np.stack([adj_self, _row_norm(adj_in), _row_norm(adj_out)], axis=0)


def normalize_skeleton_sequence(
    keypoints_seq: np.ndarray,
    bboxes_seq: np.ndarray,
    min_confidence: float = 0.3,
) -> np.ndarray:
    """Chuẩn hóa chuỗi `(T, 17, 3)` + bboxes `(T, 4)` thành tensor `(T, 17, 5)`.

    5 kênh tại mỗi khớp: `[x_norm, y_norm, dx, dy, conf_masked]`.
    Khớp có `conf < min_confidence` được mask về 0 để giảm nhiễu khi che khuất.
    """
    t_steps = len(keypoints_seq)
    out = np.zeros((t_steps, NUM_JOINTS, 5), dtype=np.float32)

    for t in range(t_steps):
        kp = keypoints_seq[t]
        x1, y1, x2, y2 = bboxes_seq[t]
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        scale = max(float(max(x2 - x1, y2 - y1)), 1.0)

        conf = kp[:, 2]
        valid = conf >= min_confidence
        x_norm = np.where(valid, np.clip((kp[:, 0] - cx) / scale, -2.0, 2.0), 0.0)
        y_norm = np.where(valid, np.clip((kp[:, 1] - cy) / scale, -2.0, 2.0), 0.0)
        c_val = np.where(valid, np.clip(conf, 0.0, 1.0), 0.0)

        out[t, :, 0] = x_norm
        out[t, :, 1] = y_norm
        out[t, :, 4] = c_val

    # Kênh vận tốc (dx, dy) giữa 2 frame liên tiếp
    if t_steps > 1:
        both_valid = (out[1:, :, 4] > 0) & (out[:-1, :, 4] > 0)
        out[1:, :, 2] = np.where(both_valid, out[1:, :, 0] - out[:-1, :, 0], 0.0)
        out[1:, :, 3] = np.where(both_valid, out[1:, :, 1] - out[:-1, :, 1], 0.0)

    return out


COCO_LR_SWAP_PAIRS: tuple[tuple[int, int], ...] = (
    (1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)
)


def flip_skeleton_batch(S: np.ndarray) -> np.ndarray:
    """Lật ngang đối xứng trái-phải chuỗi `(N, T, 17, 5)` để tăng gấp đôi dữ liệu train."""
    flipped = S.copy()
    flipped[..., 0] = -flipped[..., 0]  # Đảo dấu x_norm
    flipped[..., 2] = -flipped[..., 2]  # Đảo dấu vận tốc dx
    for left_idx, right_idx in COCO_LR_SWAP_PAIRS:
        temp = flipped[:, :, left_idx, :].copy()
        flipped[:, :, left_idx, :] = flipped[:, :, right_idx, :]
        flipped[:, :, right_idx, :] = temp
    return flipped


class SpatialGraphConv(nn.Module):
    """Tích chập không gian trên đồ thị 3 phân vùng của bộ xương."""

    def __init__(self, in_channels: int, out_channels: int, num_subsets: int = 3) -> None:
        super().__init__()
        self.num_subsets = num_subsets
        self.conv = nn.Conv2d(in_channels, out_channels * num_subsets, kernel_size=1)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: (N, C, T, V), adj: (K, V, V)
        n, _, t, v = x.shape
        x_proj = self.conv(x).view(n, self.num_subsets, -1, t, v)
        return torch.einsum("nkctv,kvw->nctw", x_proj, adj)


class STGCNBlock(nn.Module):
    """Một khối Spatial Graph Conv + Temporal Conv kèm kết nối dư (Residual)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        temporal_kernel: int = 5,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.gcn = SpatialGraphConv(in_channels, out_channels)
        self.bn1 = nn.BatchNorm2d(out_channels)
        pad = (temporal_kernel - 1) // 2
        self.tcn = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=(temporal_kernel, 1), padding=(pad, 0)),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout),
        )
        self.relu = nn.ReLU(inplace=True)
        self.residual = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm2d(out_channels),
            )
        )

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        res = self.residual(x)
        h = self.relu(self.bn1(self.gcn(x, adj)))
        h = self.tcn(h)
        return self.relu(h + res)


class FallSTGCN(nn.Module):
    """Mạng ST-GCN gọn nhẹ phân loại té ngã từ chuỗi `(N, T, 17, 5)`."""

    def __init__(self, in_channels: int = 5, dropout: float = 0.25) -> None:
        super().__init__()
        adj = torch.from_numpy(build_coco_adjacency())
        self.register_buffer("adj", adj)
        self.edge_importance = nn.ParameterList(
            [nn.Parameter(torch.ones_like(adj)) for _ in range(3)]
        )

        self.data_bn = nn.BatchNorm1d(in_channels * NUM_JOINTS)
        self.blocks = nn.ModuleList(
            [
                STGCNBlock(in_channels, 32, temporal_kernel=5, dropout=dropout),
                STGCNBlock(32, 64, temporal_kernel=5, dropout=dropout),
                STGCNBlock(64, 64, temporal_kernel=5, dropout=dropout),
            ]
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x input: (N, T, V, C) -> chuyển sang (N, C, T, V)
        n, t, v, c = x.shape
        x = x.permute(0, 3, 2, 1).contiguous().view(n, c * v, t)
        x = self.data_bn(x)
        x = x.view(n, c, v, t).permute(0, 1, 3, 2).contiguous()

        for block, imp in zip(self.blocks, self.edge_importance):
            x = block(x, self.adj * imp)

        # Global average pooling theo (T, V)
        pooled = x.mean(dim=(2, 3))
        return self.head(pooled).squeeze(-1)

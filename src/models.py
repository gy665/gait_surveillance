import math
import torch
import torch.nn as nn
import torch.nn.functional as F

MOTION_CLASSES = ["walk", "run", "idle", "fall"]


# ==========================================
# SCRATCH MODEL #1: MotionNet (30 frames)
# Input shape: (B, 30, 17, 2)
# ==========================================
class MotionMLP(nn.Module):
    def __init__(self, seq_len: int = 30, num_classes: int = 4, dropout: float = 0.3):
        super().__init__()
        in_dim = seq_len * 17 * 2  # 1020
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class MotionCNN1D(nn.Module):
    def __init__(self, num_classes: int = 4, dropout: float = 0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(34, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        # (B, T, 17, 2) -> (B, 34, T)
        b, t, _, _ = x.shape
        x = x.reshape(b, t, 34).transpose(1, 2)
        return self.head(self.conv(x))


class MotionGRU(nn.Module):
    def __init__(self, num_classes: int = 4, hidden: int = 96, dropout: float = 0.3):
        super().__init__()
        self.gru = nn.GRU(
            input_size=34, hidden_size=hidden, num_layers=2,
            batch_first=True, bidirectional=True, dropout=dropout
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, num_classes),
        )

    def forward(self, x):
        b, t, _, _ = x.shape
        x = x.reshape(b, t, 34)
        out, _ = self.gru(x)       # (B, T, 2*hidden)
        pooled = out.mean(dim=1)   # temporal average pooling
        return self.head(pooled)


# ==========================================
# SCRATCH MODEL #2: GaitID (64 frames)
# Input shape: (B, 64, 17, 2) -> 64-D L2 embedding
# ==========================================
class GaitIDNet(nn.Module):
    def __init__(self, emb_dim: int = 64, dropout: float = 0.25):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv1d(34, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 192, kernel_size=3, padding=1),
            nn.BatchNorm1d(192),
            nn.SiLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(192, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.SiLU(),
        )
        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(512, emb_dim),  # avg + max pool concat
            nn.BatchNorm1d(emb_dim),
        )

    def forward(self, x):
        b, t, _, _ = x.shape
        x = x.reshape(b, t, 34).transpose(1, 2)
        feat = self.backbone(x)                  # (B, 256, T/4)
        avg_p = feat.mean(dim=-1)
        max_p = feat.amax(dim=-1)
        emb = self.proj(torch.cat([avg_p, max_p], dim=1))
        return F.normalize(emb, p=2, dim=1)


class ArcMarginProduct(nn.Module):
    """ArcFace angular margin head used ONLY during GaitID training."""
    def __init__(self, in_features: int, out_classes: int, s: float = 16.0, m: float = 0.30):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(out_classes, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.s = s
        self.m = m
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        w_norm = F.normalize(self.weight, p=2, dim=1)
        cosine = F.linear(emb, w_norm).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        sine = torch.sqrt(1.0 - cosine ** 2)
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1.0)
        logits = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        return logits * self.s
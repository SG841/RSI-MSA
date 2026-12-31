import torch
import torch.nn.functional as F
from torch import nn

CONFIG = {
    "lr": 0.001,
    "weight_decay": 0.0001,
    "batch_size": 32,
    "epochs": 30,
    "patience": 8,
    "grad_clip": 1.0,
    "hidden_t": 128,
    "hidden_a": 16,
    "hidden_v": 32,
    "hidden_fusion": 128,
    "dropout": 0.2,
}


def masked_mean(x, mask):
    w = mask.unsqueeze(-1)
    return (x * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)


class SubNet(nn.Module):
    def __init__(self, d_in, d_h, p):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, d_h),
            nn.ReLU(),
            nn.Dropout(p),
            nn.Linear(d_h, d_h),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class LateFusion(nn.Module):
    def __init__(self, dims, cfg):
        super().__init__()
        t, a, v = cfg["hidden_t"], cfg["hidden_a"], cfg["hidden_v"]
        h, p = cfg["hidden_fusion"], cfg["dropout"]
        self.text = SubNet(dims["text"], t, p)
        self.audio = SubNet(dims["audio"], a, p)
        self.vision = SubNet(dims["vision"], v, p)
        self.head = nn.Sequential(
            nn.Dropout(p), nn.Linear(t + a + v, h), nn.ReLU(), nn.Linear(h, 1)
        )

    def forward(self, text, audio, vision, mask):
        t = self.text(masked_mean(text, mask))
        a = self.audio(masked_mean(audio, mask))
        v = self.vision(masked_mean(vision, mask))
        return {"pred": self.head(torch.cat([t, a, v], dim=-1)).squeeze(-1)}


def build_model(dims, cfg):
    return LateFusion(dims, cfg)


def compute_loss(out, label, cfg, epoch):
    return F.l1_loss(out["pred"], label)


def build_optimizer(model, cfg):
    return torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

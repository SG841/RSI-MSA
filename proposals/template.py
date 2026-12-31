"""Standalone recipe. The trusted compiler changes only the literal CONFIG below."""

import torch
import torch.nn.functional as F
from torch import nn

CONFIG = {}


def mean(x, mask):
    weights = mask.unsqueeze(-1)
    return (x * weights).sum(1) / weights.sum(1).clamp_min(1.0)


def pool(x, mask, mode):
    center = mean(x, mask)
    if mode == "cls":
        return x[:, 0]
    if mode == "cls_mix":
        return 0.5 * (center + x[:, 0])
    if mode == "inside":
        index = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
        keep = (index > 0) & (index < mask.sum(1, keepdim=True) - 1) & (mask > 0)
        return torch.where(keep.any(1, keepdim=True), mean(x, keep), center)
    if mode == "max_mix":
        peak = x.masked_fill(mask.unsqueeze(-1) == 0, -1e6).amax(1)
        return 0.75 * center + 0.25 * peak
    if mode == "unit":
        return mean(F.layer_norm(x, (x.shape[2],)), mask)
    if mode == "power":
        return center.sign() * (center.abs() + 1e-6).sqrt()
    if mode == "spread":
        sd = (mean((x - center.unsqueeze(1)).square(), mask) + 1e-6).sqrt()
        return torch.cat((center, sd), dim=1)
    if mode == "motion":
        motion = mean((x[:, 1:] - x[:, :-1]).abs(), mask[:, 1:] * mask[:, :-1])
        return torch.cat((center, motion), dim=1)
    return center


def activation(cfg):
    if cfg["act"] == "gelu":
        return nn.GELU()
    if cfg["act"] == "silu":
        return nn.SiLU()
    return nn.ReLU()


def deep_branch(d, width, p, cfg):
    return nn.Sequential(
        nn.LayerNorm(d),
        nn.Linear(d, width),
        activation(cfg),
        nn.Dropout(p),
        nn.Linear(width, width),
        activation(cfg),
    )


def projection(d, width, p, cfg):
    return nn.Sequential(nn.Dropout(p), nn.Linear(d, width), activation(cfg))


class Fusion(nn.Module):
    def __init__(self, dims, cfg):
        super().__init__()
        self.mode = cfg["fusion"]
        self.txt_pool = cfg["text_pool"]
        self.av_pool = cfg["av_pool"]
        self.noise = cfg["noise"]
        h = cfg["hidden_fusion"]
        d = dims["text"]
        factor = 2 if self.av_pool in ("spread", "motion") else 1
        a, v = factor * dims["audio"], factor * dims["vision"]
        p = cfg["dropout"]
        pt, pm = p + cfg["text_shift"], p + cfg["av_shift"]
        if self.mode == "concat":
            self.text = deep_branch(d, cfg["hidden_t"], pt, cfg)
            self.audio = deep_branch(a, cfg["hidden_a"], pm, cfg)
            self.vision = deep_branch(v, cfg["hidden_v"], pm, cfg)
            head_dim = cfg["hidden_t"] + cfg["hidden_a"] + cfg["hidden_v"]
        else:
            self.text = projection(d, h, pt, cfg)
            self.audio = projection(a, h, pm, cfg)
            self.vision = projection(v, h, pm, cfg)
            head_dim = 3 * h if self.mode in ("product", "flat") else h
        if self.mode == "gate":
            self.gates = nn.Linear(3 * h, 2)
        if self.mode == "residual":
            self.scale = nn.Parameter(torch.full((2,), 0.1))
        if self.txt_pool == "attention":
            self.attention = nn.Linear(d, 1, bias=False)
        self.head = nn.Sequential(
            nn.Dropout(p), nn.Linear(head_dim, h), activation(cfg), nn.Linear(h, 1)
        )

    def forward(self, text, audio, vision, mask):
        tx = pool(text, mask, self.txt_pool)
        if self.txt_pool == "attention":
            scores = self.attention(text).squeeze(-1).masked_fill(mask == 0, -1e6)
            tx = 0.5 * (tx + (scores.softmax(1).unsqueeze(-1) * text).sum(1))
        x, y = pool(audio, mask, self.av_pool), pool(vision, mask, self.av_pool)
        if self.training and self.noise > 0:
            x = x + self.noise * torch.randn_like(x)
            y = y + self.noise * torch.randn_like(y)
        t, a, v = self.text(tx), self.audio(x), self.vision(y)
        if self.mode in ("concat", "flat"):
            z = torch.cat((t, a, v), dim=-1)
        elif self.mode == "sum":
            z = t + a + v
        elif self.mode == "balanced":
            z = F.normalize(t, dim=1) + F.normalize(a, dim=1) + F.normalize(v, dim=1)
        elif self.mode == "gate":
            g = self.gates(torch.cat((t, a, v), dim=1)).sigmoid()
            z = t + g[:, :1] * a + g[:, 1:] * v
        elif self.mode == "residual":
            z = t + self.scale[0] * a + self.scale[1] * v
        elif self.mode == "product":
            z = torch.cat((t, t * a, t * v), dim=-1)
        else:
            raise ValueError("Unknown fusion")
        return {"pred": self.head(z).squeeze(-1)}


def build_model(dims, cfg):
    return Fusion(dims, cfg)


def compute_loss(out, label, cfg, epoch):
    z = out["pred"]
    mode = cfg["loss"]
    raw = F.l1_loss(z, label)
    if mode == "huber":
        return F.smooth_l1_loss(z, label, beta=0.5)
    if mode == "mse_mix":
        return 0.75 * raw + 0.25 * F.mse_loss(z, label)
    if mode == "ordinal":
        cut = torch.stack(
            [torch.full((), x, dtype=z.dtype, device=z.device) for x in (-1.5, -0.5, 0.0, 0.5, 1.5)]
        )
        target = (label[:, None] > cut).float()
        return raw + 0.3 * F.binary_cross_entropy_with_logits(2 * (z[:, None] - cut), target)
    if mode in ("bce_light", "bce", "bce_weak", "bce_margin"):
        scale = 2.0 if mode == "bce_margin" else 1.0
        bce = F.binary_cross_entropy_with_logits(scale * z, (label > 0).float(), reduction="none")
        weights = (label != 0).float()
        if mode == "bce_weak":
            weights = weights * (1 + (label.abs() < 1).float())
        alpha = 0.1 if mode == "bce_light" else 0.3
        return raw + alpha * (bce * weights).sum() / weights.sum().clamp_min(1)
    return raw


def build_optimizer(model, cfg):
    return torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])


def build_scheduler(optimizer, cfg, steps_per_epoch, epochs):
    if cfg["schedule"] == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps_per_epoch * epochs)
    return None

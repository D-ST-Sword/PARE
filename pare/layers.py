import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def take(split, indices):
    return {k: v[indices] for k, v in split.items() if torch.is_tensor(v)}


def corrupt(batch, generator, sigma=.1, scope='joint', kind='gaussian'):
    out = dict(batch)
    for m in ('audio', 'vision'):
        if scope not in ('joint', m):
            continue
        x, mask = batch[m], batch[m + '_mask']
        if kind == 'gaussian':
            noise = torch.randn(x.shape, device=x.device, generator=generator, dtype=x.dtype)
            out[m] = (x + sigma * noise) * mask.unsqueeze(-1)
        elif kind == 'frame_dropout':
            keep = torch.rand((*x.shape[:2], 1), device=x.device, generator=generator) >= sigma
            out[m] = x * keep * mask.unsqueeze(-1)
        else:
            raise ValueError(kind)
    return out


class TemporalEncoder(nn.Module):
    def __init__(self, inputs, dim):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(inputs, dim), nn.LayerNorm(dim), nn.GELU())
        self.temporal = nn.Conv1d(dim, dim, 3, padding=1, groups=1)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, mask):
        z = self.project(x) * mask.unsqueeze(-1)
        z = self.norm(z + F.gelu(self.temporal(z.transpose(1, 2)).transpose(1, 2)))
        return (z * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)

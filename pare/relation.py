import torch
from torch import nn
from .layers import TemporalEncoder


class RelationModel(nn.Module):
    def __init__(self, text_dim=1024, audio_dim=81, vision_dim=371,
                 dim=96, relation_dim=48, projection_dim=16):
        super().__init__()
        self.text = nn.Sequential(nn.Linear(text_dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.audio, self.vision = TemporalEncoder(audio_dim, dim), TemporalEncoder(vision_dim, dim)
        self.unimodal = nn.ModuleList([nn.Linear(dim, 1) for _ in range(3)])
        self.relations = nn.ModuleList([
            nn.Sequential(nn.Linear(4 * dim, dim), nn.GELU(), nn.Linear(dim, relation_dim), nn.LayerNorm(relation_dim))
            for _ in range(3)])
        self.basis_raw = nn.Parameter(torch.empty(3 * relation_dim, projection_dim))
        nn.init.orthogonal_(self.basis_raw)
        self.predictor = nn.Sequential(nn.Linear(3 * dim + projection_dim, dim), nn.GELU(),
                                       nn.Dropout(.2), nn.Linear(dim, 1))

    def forward(self, batch):
        z = [self.text(batch['text']), self.audio(batch['audio'], batch['audio_mask']),
             self.vision(batch['vision'], batch['vision_mask'])]
        r = torch.cat([layer(torch.cat([z[a], z[b], z[a] - z[b], z[a] * z[b]], -1))
                       for layer, (a, b) in zip(self.relations, ((0, 1), (0, 2), (1, 2)))], -1)
        basis = torch.linalg.qr(self.basis_raw, mode='reduced').Q
        selected = r @ basis
        pred = self.predictor(torch.cat([*z, selected], -1)).squeeze(-1)
        unimodal = torch.cat([head(state) for head, state in zip(self.unimodal, z)], -1)
        return dict(prediction=pred, unimodal=unimodal, relation=r, selected=selected)


def separation_penalty(selected, target, dataset):
    centered = selected - selected.mean(0)
    total = centered.square().mean()
    # Retain the signed-label objective; SIMS groups zero with nonpositive labels.
    positive = target > 0 if dataset == 'sims' else target >= 0
    between = selected.new_zeros(())
    for group in (False, True):
        indices = positive == group
        if indices.any():
            between = between + indices.float().mean() * centered[indices].mean(0).square().mean()
    return (total - between).clamp_min(0) / (total + 1e-6)

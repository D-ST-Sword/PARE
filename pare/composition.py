import torch
from torch import nn
from torch.nn import functional as F
from .relation import RelationModel, separation_penalty
from .spiking import TemporalAdapter
VARIANTS = ("base", "spiking", "relation", "combined")


class CompositionModel(RelationModel):
    def __init__(self, variant, **kwargs):
        if variant not in VARIANTS:
            raise ValueError(variant)
        super().__init__(**kwargs)
        self.variant = variant
        self.use_spiking = variant in ('spiking', 'combined')
        self.use_selection = variant in ('relation', 'combined')
        # Match the effective initial projection while retaining its 144x16 size.
        if not self.use_selection:
            with torch.no_grad():
                self.basis_raw.copy_(torch.linalg.qr(self.basis_raw, mode='reduced').Q)
        # Optional adapters must not change shared initialization or dropout RNG.
        with torch.random.fork_rng(devices=[]):
            dim = self.text[0].out_features
            self.adapters = nn.ModuleDict({m: TemporalAdapter(dim=dim)
                                           for m in ('audio', 'vision')})
        self.adapters.requires_grad_(self.use_spiking)

    def encode_temporal(self, modality, values, mask):
        encoder = getattr(self, modality)
        if not self.use_spiking:
            return encoder(values, mask)
        z = encoder.project(values) * mask.unsqueeze(-1)
        z = encoder.norm(z + F.gelu(encoder.temporal(z.transpose(1, 2)).transpose(1, 2)))
        z = self.adapters[modality](z, mask)
        return (z * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)

    def forward(self, batch):
        z = [self.text(batch['text'])] + [self.encode_temporal(m, batch[m], batch[m+'_mask'])
                                        for m in ('audio', 'vision')]
        relation = torch.cat([layer(torch.cat([z[a], z[b], z[a]-z[b], z[a]*z[b]], -1))
                             for layer, (a, b) in zip(self.relations, ((0, 1), (0, 2), (1, 2)))], -1)
        basis = torch.linalg.qr(self.basis_raw, mode='reduced').Q if self.use_selection else self.basis_raw
        selected = relation @ basis
        return dict(prediction=self.predictor(torch.cat([*z, selected], -1)).squeeze(-1),
                    unimodal=torch.cat([h(v) for h, v in zip(self.unimodal, z)], -1),
                    selected=selected, relation=relation)

    def penalty(self, output, target):
        return separation_penalty(output['selected'], target, 'urfunny') if self.use_selection else target.new_zeros(())

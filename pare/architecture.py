import torch
from torch import nn
from torch.nn import functional as F
from .composition import CompositionModel
ARCHITECTURES = ("split", "residual", "parallel", "split_free", "spiking_free")


class Model(CompositionModel):
    def __init__(self, architecture, **kwargs):
        if architecture not in ARCHITECTURES:
            raise ValueError(architecture)
        free = architecture.endswith('_free')
        super().__init__('spiking' if free else 'combined', **kwargs)
        self.architecture = architecture
        dim = self.text[0].out_features
        with torch.random.fork_rng(devices=[]):
            self.correction = nn.Sequential(nn.Linear(4*dim, dim), nn.GELU(),
                                             nn.Dropout(.2), nn.Linear(dim, 1))
            nn.init.zeros_(self.correction[-1].weight)
            nn.init.zeros_(self.correction[-1].bias)
            self.temporal_predictor = nn.Sequential(nn.Linear(3*dim, dim), nn.GELU(),
                                                    nn.Dropout(.2), nn.Linear(dim, 1))
        self.correction.requires_grad_(architecture == 'residual')
        self.temporal_predictor.requires_grad_(architecture == 'parallel')

    def states(self, batch):
        raw, spiking = [self.text(batch['text'])], []
        for modality in ('audio', 'vision'):
            encoder, mask = getattr(self, modality), batch[modality+'_mask']
            z = encoder.project(batch[modality]) * mask.unsqueeze(-1)
            z = encoder.norm(z + F.gelu(encoder.temporal(z.transpose(1, 2)).transpose(1, 2)))
            pool = lambda x: (x*mask.unsqueeze(-1)).sum(1)/mask.sum(1, keepdim=True).clamp_min(1)
            raw.append(pool(z))
            spiking.append(pool(self.adapters[modality](z, mask)))
        return raw, [raw[0], *spiking]

    def forward(self, batch):
        raw, spike = self.states(batch)
        relation_states = spike if self.architecture == 'spiking_free' else raw
        r = torch.cat([layer(torch.cat([relation_states[a], relation_states[b],
                     relation_states[a]-relation_states[b], relation_states[a]*relation_states[b]], -1))
                     for layer, (a, b) in zip(self.relations, ((0, 1), (0, 2), (1, 2)))], -1)
        q = torch.linalg.qr(self.basis_raw, mode='reduced').Q if self.use_selection else self.basis_raw
        selected = r @ q
        if self.architecture in ('split', 'split_free', 'spiking_free'):
            prediction = self.predictor(torch.cat([*spike, selected], -1)).squeeze(-1)
            branches = prediction[:, None]
        else:
            base = self.predictor(torch.cat([*raw, selected], -1)).squeeze(-1)
            if self.architecture == 'residual':
                a, v = spike[1:]
                correction = .5*torch.tanh(self.correction(torch.cat([a, v, a*v, a-v], -1)).squeeze(-1))
                prediction = base + correction
                branches = prediction[:, None]
            else:
                temporal = self.temporal_predictor(torch.cat(spike, -1)).squeeze(-1)
                branches = torch.stack([base, temporal], -1)
                prediction = branches.mean(-1)
        return dict(prediction=prediction, selected=selected, relation=r, branches=branches,
                    unimodal=torch.cat([h(z) for h, z in zip(self.unimodal, spike)], -1))

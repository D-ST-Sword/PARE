import numpy as np
from torch import nn
from .architecture import Model
from .relation import separation_penalty

SARCASM_DATASETS = ('mustard', 'mustardpp')
DATASETS = (*SARCASM_DATASETS, 'sims', 'urfunny')
DIMS = {'mustard': (1024, 25, 2048), 'mustardpp': (1024, 25, 2048), 'urfunny': (1024, 81, 371),
        'sims': (768, 33, 709)}


class Proposal(Model):
    """The paper's fixed parallel relational/temporal neural proposal."""
    def __init__(self, dataset):
        if dataset not in DATASETS:
            raise ValueError(dataset)
        t, a, v = DIMS[dataset]
        super().__init__('parallel', text_dim=t, audio_dim=a, vision_dim=v)
        self.dataset = dataset
        for layer in self.modules():
            if isinstance(layer, nn.Dropout):
                layer.p = .4

    def penalty(self, out, target):
        return separation_penalty(out['selected'], target, self.dataset)


def bound_proposal(dataset, prediction):
    if dataset not in DATASETS:
        raise ValueError(dataset)
    p = np.asarray(prediction, dtype=np.float64)
    return np.clip(p, -1, 1) if dataset == 'sims' else np.tanh(p / 2)


def compose(reference, proposal, tau=3.):
    """Apply the closed-form proximal map to already bounded scores."""
    a, n = np.asarray(reference), np.asarray(proposal)
    if tau < 0 or not np.isfinite(tau):
        raise ValueError('tau must be finite and nonnegative')
    if a.shape != n.shape or not (np.isfinite(a).all() and np.isfinite(n).all()):
        raise ValueError('Scores must be aligned and finite')
    if max(np.abs(a).max(), np.abs(n).max()) > 1 + 1e-6:
        raise ValueError('Bound scores before proximal composition')
    return (tau * a + n) / (tau + 1)

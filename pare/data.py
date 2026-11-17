"""Portable input adapter for the archived, already normalized feature contract."""
import json
from pathlib import Path
import numpy as np
import torch
from .model import DIMS


def load_npz(path, dataset):
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k].copy() for k in ('ids', 'target', 'text', 'audio', 'vision',
                                       'audio_mask', 'vision_mask')}
    n = len(data['ids'])
    if n == 0 or len(set(data['ids'])) != n:
        raise ValueError('IDs must be nonempty and unique')
    if data['target'].shape != (n,):
        raise ValueError('target must be a vector')
    for name, dim in zip(('text', 'audio', 'vision'), DIMS[dataset]):
        x = data[name]
        shape_ok = x.shape == (n, dim) if name == 'text' else x.ndim == 3 and x.shape[0] == n and x.shape[-1] == dim
        if not shape_ok or not np.isfinite(x).all():
            raise ValueError(f'Invalid {name} shape or values')
        if name != 'text':
            mask = data[name + '_mask']
            if mask.dtype != np.bool_ or mask.shape != x.shape[:2] or not mask.any(1).all():
                raise ValueError(f'Invalid {name} mask')
            if not np.all(x[~mask] == 0):
                raise ValueError('Padded frames must be zero')
    y = data['target']
    if not np.isfinite(y).all() or np.max(np.abs(y)) > 1:
        raise ValueError('Targets must lie in [-1,1]')
    if dataset != 'sims' and not np.isin(y, [-1, 1]).all():
        raise ValueError('Classification targets must be -1 or +1')
    return data


def tensors(data, device):
    return {k: v if k == 'ids' else torch.as_tensor(v, device=device,
             dtype=torch.bool if k.endswith('_mask') else torch.float32)
            for k, v in data.items()}


def disjoint(*splits):
    seen = set()
    for data in splits:
        ids = set(data['ids'])
        if seen & ids:
            raise ValueError('Split IDs overlap')
        seen |= ids


def write_json(path, value):
    path = Path(path)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')

import numpy as np
from sklearn.preprocessing import StandardScaler, normalize


def pooled(data):
    values=[data['text'].astype(np.float64)]
    for name in ('audio','vision'):
        x=data[name].astype(np.float64);mask=data[name+'_mask'][...,None]
        n=mask.sum(1).clip(min=1)
        mean=(x*mask).sum(1)/n
        var=(((x-mean[:,None,:])*mask)**2).sum(1)/n
        values.append(np.concatenate([mean,np.sqrt(np.maximum(var,0))],axis=1))
    return values


def kernel(left, right, kind, gamma):
    parts = [np.exp(-gamma * np.maximum(2 - 2 * x @ y.T, 0)) for x, y in zip(left, right)]
    additive = sum(parts) / 3
    if kind == 'additive':
        return additive.astype(np.float64)
    if kind == 'text_anchor':
        return (.6 * parts[0] + .2 * parts[1] + .2 * parts[2]).astype(np.float64)
    pair = (parts[0]*parts[1] + parts[0]*parts[2] + parts[1]*parts[2]) / 3
    return (.5 * additive + .5 * pair).astype(np.float64)


def features(raw, ix, scalers=None):
    if scalers is None:
        scalers = [StandardScaler().fit(x[ix]) for x in raw]
    values = [normalize(s.transform(x[ix]).astype(np.float64)) for x, s in zip(raw, scalers)]
    return values, scalers
